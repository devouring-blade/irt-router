"""Bước 3 & 6g: Huấn luyện bản cuối của cấu hình được chọn trên toàn bộ 3.560 câu train, xuất gói mô hình ra data/router/v1/final/ và cung cấp hàm suy luận thời gian thực.

Hỗ trợ:
  - Mọi cấu hình embedding Vòng A/B (e5_base, e5_small, gte_base; chế độ B1, B2, B3, B4)
  - Mọi tổ hợp đặc trưng Vòng C (31 đặc trưng v1 + C1, C2, C3, C4, C5 k=10 láng giềng gần nhất)
  - Mọi đầu ra IRT Vòng D (mlp64, mlp256, linear, lightgbm_pca64)
  - Mọi bộ hiệu chỉnh (isotonic, platt, temperature) fit nghiêm ngặt trên OOF train P_raw
  - Xuất encoder sang ONNX fp32 (tách bảng word_embeddings mmap để không tràn RAM 8 GB) và đo độ trễ 1 luồng CPU.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import pickle
import statistics
import sys
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402
import scipy.optimize  # noqa: E402
import scipy.special  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402

env_guard.enforce_torch_single_thread()
torch.set_default_dtype(torch.float32)

from request_utils import (  # noqa: E402
    C5_COLS,
    V1_31_COLS,
    V1_LOG1P_COLS,
    extract_all_features_from_parsed,
    format_request_text,
    parse_request_parts,
    transform_feature_matrix,
)
from step3_embed import (  # noqa: E402
    MODEL_CATALOG,
    build_chunks_for_mode,
    encode_chunk_list,
    get_ram_mb,
    load_hf_encoder,
)
from step3_experiments import (  # noqa: E402
    FEAT_GROUP_MAP,
    GROUPS,
    MODELS_11,
    JointIRTPredictor,
    _get_c4_dropout_vector,
    compute_knn_c5_for_split,
    get_train_context,
    load_train_emb,
    train_joint_irt_once,
)

DATA_DIR = ROOT / "data" / "router" / "v1"
FINAL_DIR = DATA_DIR / "final"
ONNX_DIR = DATA_DIR / "onnx"


def fit_calibrator_on_oof(P_raw_oof: np.ndarray, Y_mat: np.ndarray, real_mask: np.ndarray, method: str) -> dict[str, Any]:
    p_tr = np.clip(P_raw_oof[real_mask], 1e-6, 1.0 - 1e-6)
    y_tr = Y_mat[real_mask].astype(np.int64)

    if method == "isotonic":
        iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
        iso.fit(p_tr, y_tr)
        return {
            "method": "isotonic",
            "x_thresholds": [float(x) for x in iso.X_thresholds_],
            "y_thresholds": [float(y) for y in iso.y_thresholds_],
        }
    if method == "platt":
        z_tr = scipy.special.logit(p_tr).reshape(-1, 1)
        lr_cal = LogisticRegression(C=1e4, solver="lbfgs").fit(z_tr, y_tr)
        return {
            "method": "platt",
            "coef": float(lr_cal.coef_[0, 0]),
            "intercept": float(lr_cal.intercept_[0]),
        }
    if method == "temperature":
        z_tr = scipy.special.logit(p_tr)

        def _nll(log_t: float) -> float:
            zz = z_tr * float(np.exp(-log_t))
            return float(np.mean(np.where(y_tr == 1, np.logaddexp(0.0, -zz), np.logaddexp(0.0, zz))))

        res = scipy.optimize.minimize_scalar(_nll, bounds=(-3.0, 3.0), method="bounded")
        return {"method": "temperature", "T": float(np.exp(res.x))}
    return {"method": "none"}


def apply_calibrator_obj(P_raw: np.ndarray, cal_obj: dict[str, Any]) -> np.ndarray:
    m = cal_obj["method"]
    p = np.clip(P_raw, 1e-6, 1.0 - 1e-6)
    if m == "isotonic":
        xs = np.asarray(cal_obj["x_thresholds"], dtype=np.float64)
        ys = np.asarray(cal_obj["y_thresholds"], dtype=np.float64)
        return np.interp(p, xs, ys)
    if m == "platt":
        z = scipy.special.logit(p)
        return scipy.special.expit(float(cal_obj["coef"]) * z + float(cal_obj["intercept"]))
    if m == "temperature":
        z = scipy.special.logit(p)
        return scipy.special.expit(z / float(cal_obj["T"]))
    return p


def train_and_export_config(exp_name: str, out_dir: Path = FINAL_DIR) -> dict[str, Any]:
    """Train một cấu hình (từ data/router/v1/oof/<exp_name>.json) trên toàn bộ 3.560 câu train và xuất ra out_dir."""
    out_dir.mkdir(parents=True, exist_ok=True)
    ctx = get_train_context()
    exp_rec = json.loads((DATA_DIR / "oof" / f"{exp_name}.json").read_text(encoding="utf-8"))
    oof_npz = np.load(DATA_DIR / "oof" / f"{exp_name}.npz")

    emb_cfg = exp_rec["emb_cfg"]
    feat_groups: list[str] = list(exp_rec["feat_groups"])
    head_type: str = exp_rec["head_type"]
    cal_method: str = exp_rec["calibration"]

    emb_tr, emb_meta = load_train_emb(emb_cfg)
    irt_full = json.loads((DATA_DIR / "irt_params.json").read_text(encoding="utf-8"))
    cost_table = json.loads((DATA_DIR / "cost_latency_table.json").read_text(encoding="utf-8"))

    theta_full = np.empty((len(MODELS_11), len(GROUPS)), dtype=np.float64)
    for mj, m in enumerate(MODELS_11):
        for gj, g in enumerate(GROUPS):
            theta_full[mj, gj] = float(irt_full["theta"][m][g])

    full_items_irt = {}
    for it, info in irt_full["items"].items():
        full_items_irt[it] = {
            **info,
            "log_a": float(math.log(max(float(info["a"]), 1e-12))),
        }

    # Xây ma trận đặc trưng trên toàn bộ 3.560 câu train
    base_cols = list(V1_31_COLS)
    for fg in feat_groups:
        if fg in FEAT_GROUP_MAP:
            base_cols.extend(FEAT_GROUP_MAP[fg])
    raw_mat = ctx["df_feat"][base_cols].to_numpy(dtype=np.float64)
    f_mat = transform_feature_matrix(raw_mat, base_cols)
    all_feat_cols = list(base_cols)

    all_tr_idx = np.arange(len(ctx["train_ids"]), dtype=np.int64)
    if "C5" in feat_groups:
        c5_mat = compute_knn_c5_for_split(
            emb_tr, all_tr_idx, all_tr_idx, full_items_irt, ctx["train_ids"], ctx["y_group_idx"], k_nn=10
        )
        f_mat = np.hstack([f_mat, c5_mat]).astype(np.float32)
        all_feat_cols.extend(C5_COLS)

        # Lưu chỉ mục kNN train để phục vụ runtime
        ref_norm = emb_tr.astype(np.float32, copy=True)
        ref_norm /= np.maximum(np.linalg.norm(ref_norm, axis=1, keepdims=True), 1e-9)
        np.savez_compressed(
            out_dir / "knn_train_index.npz",
            emb_norm=ref_norm,
            b=np.array([float(full_items_irt[it]["b"]) for it in ctx["train_ids"]], dtype=np.float32),
            a=np.array([float(full_items_irt[it]["a"]) for it in ctx["train_ids"]], dtype=np.float32),
            log_a=np.array([float(full_items_irt[it]["log_a"]) for it in ctx["train_ids"]], dtype=np.float32),
            group_idx=ctx["y_group_idx"].astype(np.int64),
        )

    f64 = f_mat.astype(np.float64)
    mean = f64.mean(axis=0, keepdims=True)
    std = f64.std(axis=0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)
    scale = 1.0 / math.sqrt(max(f_mat.shape[1], 1))
    f_scaled = (np.clip((f64 - mean) / std, -8.0, 8.0) * scale).astype(np.float32)

    hps = exp_rec["chosen_hparams"]
    if head_type in ("mlp64", "mlp256", "linear"):
        hidden_dim = 64 if head_type == "mlp64" else (256 if head_type == "mlp256" else 0)
        dropout = 0.30 if head_type == "mlp256" else 0.20
        lr = float(statistics.mode([h["lr"] for h in hps]))
        wd = float(statistics.mode([h["weight_decay"] for h in hps]))
        epochs = int(round(statistics.median([h["epochs"] for h in hps])))

        X_tr = np.hstack([emb_tr, f_scaled]).astype(np.float32)
        c4_sl, c4_def = (
            _get_c4_dropout_vector(emb_tr.shape[1], all_feat_cols, {"mean": mean, "std": std, "scale": scale})
            if "C4" in feat_groups
            else (None, None)
        )
        init_b = float(np.mean([full_items_irt[it]["b"] for it in ctx["train_ids"]]))
        init_la = float(np.mean([full_items_irt[it]["log_a"] for it in ctx["train_ids"]]))

        model, _, _ = train_joint_irt_once(
            x_tr=X_tr,
            Y_tr=ctx["Y_mat"],
            real_tr=ctx["real_mask"],
            y_grp_tr=ctx["y_group_idx"],
            init_b=init_b,
            init_la=init_la,
            theta_k=theta_full,
            hidden_dim=hidden_dim,
            dropout=dropout,
            lr=lr,
            weight_decay=wd,
            max_epochs=epochs,
            patience=epochs + 5,
            batch_size=512,
            seed=42,
            fixed_epochs=epochs,
            c4_slice=c4_sl,
            c4_default_scaled=c4_def,
        )
        torch.save(model.state_dict(), out_dir / "weights.pt")
        arch_info = {
            "head_type": head_type,
            "in_dim": int(X_tr.shape[1]),
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "lr": lr,
            "weight_decay": wd,
            "epochs": epochs,
        }
    elif head_type == "lightgbm_pca64":
        import lightgbm as lgb

        n_est_g = int(round(statistics.median([h["n_est_g"] for h in hps])))
        n_est_b = int(round(statistics.median([h["n_est_b"] for h in hps])))
        n_est_a = int(round(statistics.median([h["n_est_a"] for h in hps])))

        pca = PCA(n_components=64, random_state=42)
        e_pca = pca.fit_transform(emb_tr)
        X_lgb = np.hstack([e_pca, f_mat]).astype(np.float32)

        b_all = np.array([float(full_items_irt[it]["b"]) for it in ctx["train_ids"]])
        la_all = np.array([float(full_items_irt[it]["log_a"]) for it in ctx["train_ids"]])

        clf_g = lgb.LGBMClassifier(
            objective="multiclass", num_class=6, n_estimators=n_est_g, learning_rate=0.05,
            num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
            n_jobs=1, random_state=42, verbose=-1,
        ).fit(X_lgb, ctx["y_group_idx"])
        reg_b = lgb.LGBMRegressor(
            n_estimators=n_est_b, learning_rate=0.05, num_leaves=31, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=142, verbose=-1,
        ).fit(X_lgb, b_all)
        reg_a = lgb.LGBMRegressor(
            n_estimators=n_est_a, learning_rate=0.05, num_leaves=31, min_child_samples=20,
            subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=242, verbose=-1,
        ).fit(X_lgb, la_all)

        with (out_dir / "lgbm_bundle.pkl").open("wb") as fp:
            pickle.dump({"pca": pca, "clf_g": clf_g, "reg_b": reg_b, "reg_a": reg_a}, fp)
        arch_info = {
            "head_type": "lightgbm_pca64",
            "pca_dim": 64,
            "n_est_g": n_est_g,
            "n_est_b": n_est_b,
            "n_est_a": n_est_a,
        }
    else:
        raise ValueError(f"Không hỗ trợ xuất head_type={head_type}")

    _praw = oof_npz["P_raw"].astype(np.float64)
    # 2026-12-08: câu Y luôn ở phần train (fold=-1) không có dự đoán OOF -> bỏ khỏi bước fit hiệu chỉnh
    _cal_mask = ctx["real_mask"] & np.isfinite(_praw)
    cal_obj = fit_calibrator_on_oof(np.nan_to_num(_praw, nan=0.5), ctx["Y_mat"], _cal_mask, cal_method)
    (out_dir / "calibrator.json").write_text(json.dumps(cal_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    scaler_obj = {
        "feature_cols": all_feat_cols,
        "base_feature_cols": base_cols,
        "feat_groups": feat_groups,
        "log1p_cols": sorted(V1_LOG1P_COLS),
        "mean": [float(x) for x in mean.ravel()],
        "std": [float(x) for x in std.ravel()],
        "feat_scale": float(scale),
        "clip_abs": 8.0,
    }
    (out_dir / "feature_scaler.json").write_text(json.dumps(scaler_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    model_key = emb_meta["model_key"]
    mspec = MODEL_CATALOG[model_key]
    cfg_obj = {
        "version": "v1_retrain",
        "created_at": dt.datetime.now().astimezone().isoformat(),
        "exp_name": exp_name,
        "description": exp_rec["description"],
        "embedding": {
            "emb_cfg": emb_cfg,
            "model_key": model_key,
            "hf_model": mspec["hf_model"],
            "max_length": int(emb_meta.get("max_length", mspec["max_length"])),
            "prefix": mspec["prefix"],
            "pooling": mspec["pooling"],
            "trust_remote_code": mspec["trust_remote_code"],
            "b_mode": emb_meta["b_mode"],
            "dim": int(emb_tr.shape[1]),
            "preferred_backend": emb_meta.get("bench_1thread", {}).get("backend", "torch"),
        },
        "architecture": arch_info,
        "calibration_method": cal_method,
        "n_train_items": len(ctx["train_ids"]),
        "groups": GROUPS,
        "models": MODELS_11,
        "order_cheap_to_expensive": cost_table["order_cheap_to_expensive_11"],
        "theta": irt_full["theta"],
        "new_models": irt_full.get("new_models", {}),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg_obj, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[export] Đã đóng gói mô hình {exp_name!r} -> {out_dir}", flush=True)
    return cfg_obj


# ---------------------------------------------------------------------------
# ONNX Runtime 1-thread exporter & wrapper (tách bảng word_embeddings mmap)
# ---------------------------------------------------------------------------

class OnnxSplitEncoder:
    """Chạy 12 lớp Transformer bằng ONNX Runtime (1 luồng, ORT_ENABLE_ALL), giữ bảng từ vựng ở torch mmap."""

    def __init__(self, onnx_path: Path, torch_encoder: Any, num_threads: int = 1) -> None:
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = int(num_threads)
        so.inter_op_num_threads = 1
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.word_emb = torch_encoder.embeddings.word_embeddings
        self.config = torch_encoder.config

    def __call__(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **_: Any):
        with torch.inference_mode():
            w_emb = self.word_emb(input_ids).float().cpu().numpy()
        out = self.sess.run(
            ["last_hidden_state"],
            {
                "inputs_embeds": w_emb,
                "attention_mask": attention_mask.cpu().numpy().astype(np.int64),
            },
        )[0]
        return SimpleNamespace(last_hidden_state=torch.from_numpy(out))


def export_onnx_for_model_key(model_key: str) -> Path:
    ONNX_DIR.mkdir(parents=True, exist_ok=True)
    onnx_path = ONNX_DIR / f"{model_key}_fp32.onnx"
    if onnx_path.exists():
        return onnx_path

    mspec = MODEL_CATALOG[model_key]
    _, enc = load_hf_encoder(
        mspec["hf_model"],
        trust_remote_code=mspec["trust_remote_code"],
        revision=mspec.get("revision"),
    )

    class _Wrap(torch.nn.Module):
        def __init__(self, e):
            super().__init__()
            self.e = e

        def forward(self, inputs_embeds, attention_mask):
            return self.e(inputs_embeds=inputs_embeds, attention_mask=attention_mask).last_hidden_state

    ids = torch.tensor([[0] + [100] * 30 + [2]], dtype=torch.long)
    with torch.inference_mode():
        emb = enc.embeddings.word_embeddings(ids).clone()

    t0 = time.perf_counter()
    torch.onnx.export(
        _Wrap(enc).eval(),
        (emb, torch.ones_like(ids)),
        str(onnx_path),
        input_names=["inputs_embeds", "attention_mask"],
        output_names=["last_hidden_state"],
        dynamic_axes={
            "inputs_embeds": {0: "b", 1: "s"},
            "attention_mask": {0: "b", 1: "s"},
            "last_hidden_state": {0: "b", 1: "s"},
        },
        opset_version=17,
        do_constant_folding=False,
        dynamo=False,
    )
    print(f"[onnx] Đã xuất {onnx_path} ({onnx_path.stat().st_size/1e6:.1f} MB) trong {time.perf_counter()-t0:.1f}s", flush=True)
    return onnx_path


# ---------------------------------------------------------------------------
# Bộ suy luận trực tiếp (dùng trong router_service.py và đo độ trễ)
# ---------------------------------------------------------------------------

class V1PredictorRuntime:
    def __init__(self, final_dir: Path = FINAL_DIR, backend: str = "torch") -> None:
        env_guard.enforce_torch_single_thread()
        t0 = time.perf_counter()
        self.final_dir = Path(final_dir)
        self.backend = backend

        self.cfg = json.loads((self.final_dir / "config.json").read_text(encoding="utf-8"))
        self.scaler = json.loads((self.final_dir / "feature_scaler.json").read_text(encoding="utf-8"))
        self.calibrator = json.loads((self.final_dir / "calibrator.json").read_text(encoding="utf-8"))

        emb_info = self.cfg["embedding"]
        self.model_key = emb_info["model_key"]
        self.mspec = MODEL_CATALOG[self.model_key]
        self.b_mode = emb_info["b_mode"]

        self.tokenizer, torch_enc = load_hf_encoder(
            emb_info["hf_model"],
            trust_remote_code=bool(emb_info.get("trust_remote_code", False)),
            revision=self.mspec.get("revision"),
        )
        if backend == "onnx":
            onnx_p = export_onnx_for_model_key(self.model_key)
            self.encoder: Any = OnnxSplitEncoder(onnx_p, torch_enc, num_threads=1)
        else:
            self.encoder = torch_enc
        self.hidden_size = int(torch_enc.config.hidden_size)
        self.pad_id = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0

        arch = self.cfg["architecture"]
        self.head_type = arch["head_type"]
        if self.head_type in ("mlp64", "mlp256", "linear"):
            self.head = JointIRTPredictor(
                in_dim=int(arch["in_dim"]),
                hidden_dim=int(arch["hidden_dim"]),
                dropout=float(arch["dropout"]),
            )
            sd = torch.load(self.final_dir / "weights.pt", map_location="cpu", weights_only=True)
            self.head.load_state_dict(sd)
            self.head.eval()
            self.lgbm_bundle = None
        else:
            with (self.final_dir / "lgbm_bundle.pkl").open("rb") as fp:
                self.lgbm_bundle = pickle.load(fp)
            self.head = None

        self.knn_index = None
        if "C5" in self.scaler["feat_groups"]:
            z_knn = np.load(self.final_dir / "knn_train_index.npz")
            self.knn_index = {k: z_knn[k] for k in z_knn.files}

        self.groups: list[str] = list(self.cfg["groups"])
        self.models: list[str] = list(self.cfg["models"])
        self.order_cheap: list[str] = list(self.cfg["order_cheap_to_expensive"])

        self.theta_mat = np.empty((len(self.models), len(self.groups)), dtype=np.float64)
        for mj, m in enumerate(self.models):
            for gj, g in enumerate(self.groups):
                self.theta_mat[mj, gj] = float(self.cfg["theta"][m][g])

        self.base_cols: list[str] = list(self.scaler["base_feature_cols"])
        self.feature_cols: list[str] = list(self.scaler["feature_cols"])
        self.mean = np.asarray(self.scaler["mean"], dtype=np.float64)
        self.std = np.asarray(self.scaler["std"], dtype=np.float64)
        self.feat_scale = float(self.scaler["feat_scale"])
        self.clip_abs = float(self.scaler["clip_abs"])
        self.load_time_s = time.perf_counter() - t0

    def predict(self, req: dict[str, Any]) -> dict[str, Any]:
        env_guard.enforce_torch_single_thread()
        parsed = parse_request_parts(req)

        # 1. Tokenize & build chunks
        q_chunks, _, r_chunks, _ = build_chunks_for_mode([parsed], self.tokenizer, self.mspec, self.b_mode)
        v_q, _ = encode_chunk_list(
            self.encoder, [0], q_chunks, self.pad_id, self.mspec["pooling"], 8192, 1, self.hidden_size
        )
        if r_chunks is not None:
            v_r, _ = encode_chunk_list(
                self.encoder, [0], r_chunks, self.pad_id, self.mspec["pooling"], 8192, 1, self.hidden_size
            )
            emb_vec = np.concatenate([v_q[0], v_r[0]]).astype(np.float32)
        else:
            emb_vec = v_q[0]

        # 2. Numeric features (khớp 100% cách đếm token của step3_prepare.py)
        full_txt = format_request_text(parsed["full_question"], parsed["tools"], parsed["choices"], prefix="query: ")
        n_tok_full = len(self.tokenizer.encode(full_txt, truncation=False, add_special_tokens=True))
        n_tok_q = len(self.tokenizer.encode(parsed["full_question"], truncation=False, add_special_tokens=True))
        fdict = extract_all_features_from_parsed(parsed, n_tok_full, n_tok_q)

        raw_base = np.array([[float(fdict[c]) for c in self.base_cols]], dtype=np.float64)
        f_vec = transform_feature_matrix(raw_base, self.base_cols)  # [1, D_base]

        if self.knn_index is not None:
            qv = emb_vec.astype(np.float32, copy=True)
            qv /= max(float(np.linalg.norm(qv)), 1e-9)
            sims = self.knn_index["emb_norm"] @ qv
            top10 = np.argpartition(-sims, kth=9)[:10]
            s_nb = np.maximum(sims[top10].astype(np.float64), 0.0)
            w = (s_nb / s_nb.sum()) if s_nb.sum() > 1e-9 else np.full(10, 0.1)
            b_nb = self.knn_index["b"][top10].astype(np.float64)
            a_nb = self.knn_index["a"][top10].astype(np.float64)
            la_nb = self.knn_index["log_a"][top10].astype(np.float64)
            g_nb = self.knn_index["group_idx"][top10]
            c5 = np.zeros((1, len(C5_COLS)), dtype=np.float32)
            c5[0, 0] = float(np.mean(b_nb))
            c5[0, 1] = float(np.sum(w * b_nb))
            c5[0, 2] = float(np.std(b_nb))
            c5[0, 3] = float(np.mean(a_nb))
            c5[0, 4] = float(np.mean(la_nb))
            c5[0, 5] = float(np.mean(s_nb))
            c5[0, 6] = float(np.max(s_nb))
            for gc_i in range(6):
                c5[0, 7 + gc_i] = float(np.mean(g_nb == gc_i))
            f_vec = np.hstack([f_vec, c5]).astype(np.float32)

        # 3. Head forward
        if self.head is not None:
            f_std = (np.clip((f_vec.astype(np.float64) - self.mean) / self.std, -self.clip_abs, self.clip_abs) * self.feat_scale).astype(np.float32)
            x_in = np.hstack([emb_vec[None, :], f_std]).astype(np.float32)
            with torch.inference_mode():
                lg, b_t, la_t = self.head(torch.from_numpy(x_in))
                pg_arr = F.softmax(lg[0], dim=-1).cpu().numpy().astype(np.float64)
                b_val = float(b_t[0].item())
                la_val = float(la_t[0].item())
        else:
            assert self.lgbm_bundle is not None
            e_pca = self.lgbm_bundle["pca"].transform(emb_vec[None, :])
            x_lgb = np.hstack([e_pca, f_vec]).astype(np.float32)
            pg_arr = self.lgbm_bundle["clf_g"].predict_proba(x_lgb)[0].astype(np.float64)
            b_val = float(self.lgbm_bundle["reg_b"].predict(x_lgb)[0])
            la_val = float(np.clip(self.lgbm_bundle["reg_a"].predict(x_lgb)[0], -2.5, 2.5))

        a_val = float(math.exp(la_val))
        z = a_val * (self.theta_mat - b_val)  # [11, 6]
        p_raw = scipy.special.expit(z) @ pg_arr  # [11]
        p_cal = apply_calibrator_obj(p_raw, self.calibrator)

        return {
            "P": {self.models[i]: float(p_cal[i]) for i in range(len(self.models))},
            "P_raw": {self.models[i]: float(p_raw[i]) for i in range(len(self.models))},
            "p_group": {self.groups[g]: float(pg_arr[g]) for g in range(len(self.groups))},
            "b": b_val,
            "a": a_val,
            "log_a": la_val,
        }


def benchmark_runtime(final_dir: Path, backend: str = "torch", n_samples: int = 100) -> dict[str, Any]:
    rt = V1PredictorRuntime(final_dir=final_dir, backend=backend)
    reqs = [
        json.loads(l)
        for l in (ROOT / "data" / "gateway" / "v1" / "requests.jsonl").read_text(encoding="utf-8").splitlines()
        if l.strip()
    ]
    tr_reqs = sorted([r for r in reqs if r["split"] == "train"], key=lambda r: r["meta"]["prompt_tokens"])
    sample = [tr_reqs[int(round(k * (len(tr_reqs) - 1) / (n_samples - 1)))] for k in range(n_samples)]

    for w in sample[:5]:
        _ = rt.predict(w)

    lats = []
    for r in sample:
        t0 = time.perf_counter()
        _ = rt.predict(r)
        lats.append((time.perf_counter() - t0) * 1000.0)
    arr = np.array(lats, dtype=np.float64)
    rss_mb, peak_mb = get_ram_mb()
    return {
        "backend": backend,
        "threads": int(torch.get_num_threads()),
        "n_train_samples": n_samples,
        "load_time_s": round(rt.load_time_s, 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "mean_ms": round(float(np.mean(arr)), 2),
        "max_ms": round(float(np.max(arr)), 2),
        "ram_resident_mb": round(rss_mb, 1),
        "ram_peak_mb": round(peak_mb, 1),
    }


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-name", type=str, required=True)
    ap.add_argument("--out-dir", type=str, default=str(FINAL_DIR))
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--bench-onnx", action="store_true")
    args = ap.parse_args()

    out_p = Path(args.out_dir)
    train_and_export_config(args.exp_name, out_dir=out_p)
    if args.bench:
        res_t = benchmark_runtime(out_p, backend="torch")
        print("[bench torch 1T]", json.dumps(res_t), flush=True)
    if args.bench_onnx:
        res_o = benchmark_runtime(out_p, backend="onnx")
        print("[bench onnx 1T]", json.dumps(res_o), flush=True)


if __name__ == "__main__":
    main()
