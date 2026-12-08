"""Bước 3: Khung huấn luyện và đánh giá 5-fold OOF cho 4 vòng thử nghiệm bộ đoán (Vòng A, B, C, D).

Quy tắc bắt buộc:
  - 5-fold theo provenance.group_id CHỈ trên 3.560 câu train (data/router/v1/folds.json, seed=42).
  - Tuyệt đối không chạm 305 câu test.
  - Loss mạng IRT: BCE chỉ trên ô THẬT của train + 0.3 * CE nhóm (phụ). θ cố định từ irt_folds/fold_k.json trong CV.
  - Chỉ số chấm trên ô THẬT của phần giấu (29.767 ô thật):
      + log-loss kèm KTC 95% bằng bootstrap theo câu (B=200, seed=42, giữ cặp câu giống nhau cho mọi cấu hình),
      + AUC, ECE (10 bin), độ chính xác đoán nhóm,
      + APGR của luật chọn Bước 5 trên dự đoán OOF (τ quét 0,50..0,99, L không giới hạn).
  - Thời gian suy luận p50/p95 trên CPU 1 luồng và RAM đỉnh đọc từ metadata đo thực nghiệm của từng embedding + thời gian đầu ra.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import scipy.optimize  # noqa: E402
import scipy.special  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402
from sklearn.isotonic import IsotonicRegression  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402

env_guard.enforce_torch_single_thread()

sys.path.insert(0, str(ROOT / "scripts" / "router"))
import evaluate as EVAL_MOD  # noqa: E402
import irt_fit  # noqa: E402

from request_utils import (  # noqa: E402
    C1_COLS,
    C2_COLS,
    C3_COLS,
    C4_COLS,
    C5_COLS,
    KNOWN_DOMAINS,
    KNOWN_USE_CASES,
    V1_31_COLS,
    transform_feature_matrix,
)

env_guard.enforce_torch_single_thread()
torch.set_default_dtype(torch.float32)

V1_DIR = ROOT / "data" / "gateway" / "v1"
DATA_DIR = ROOT / "data" / "router" / "v1"
EMB_DIR = DATA_DIR / "emb"
OOF_DIR = DATA_DIR / "oof"
IRT_FOLDS_DIR = DATA_DIR / "irt_folds"

GROUPS = ["Biến đổi", "Hành động", "Kiến thức", "Suy luận", "Sáng tạo", "Đọc"]
MODELS_11 = [
    "chat-claude-haiku-5-5",
    "chat-claude-opus-5-5",
    "chat-claude-sonnet-5-5",
    "chat-gemini-4-carbon",
    "chat-gemini-4-hydrogen",
    "chat-gemini-4-neon",
    "chat-gpt-6.2-astra",  # 2026-12-08: 12 model
    "chat-gpt-6.2-sol",
    "deepseek-v4-flash",
    "gemini-3.1-flash-lite",
    "gpt-5.6-luna",
    "qwen-flash",
]
WEAK_5 = {
    "qwen-flash",
    "gpt-5.6-luna",
    "gemini-3.1-flash-lite",
    "deepseek-v4-flash",
    "chat-claude-haiku-5-5",
}
STRONG_6 = set(MODELS_11) - WEAK_5
TAUS_SWEEP = [round(float(x), 2) for x in np.arange(0.50, 0.995, 0.01)]

FEAT_GROUP_MAP = {
    "C1": C1_COLS,
    "C2": C2_COLS,
    "C3": C3_COLS,
    "C4": C4_COLS,
}

_STATE_CACHE: dict[str, Any] = {}


# ---------------------------------------------------------------------------
# Nạp dữ liệu train chuẩn (3.560 câu, 0 ô test)
# ---------------------------------------------------------------------------

def get_train_context() -> dict[str, Any]:
    if "ctx" in _STATE_CACHE:
        return _STATE_CACHE["ctx"]

    all_ids: list[str] = json.loads((DATA_DIR / "ids.json").read_text(encoding="utf-8"))
    all_id_pos = {it: i for i, it in enumerate(all_ids)}

    folds_dict: dict[str, int] = json.loads((DATA_DIR / "folds.json").read_text(encoding="utf-8"))
    train_ids = sorted(folds_dict.keys())
    N = len(train_ids)
    assert N == 3560
    train_row_in_all = np.array([all_id_pos[it] for it in train_ids], dtype=np.int64)
    fold_arr = np.array([int(folds_dict[it]) for it in train_ids], dtype=np.int64)

    reqs = [json.loads(l) for l in (V1_DIR / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    req_by_id = {r["id"]: r for r in reqs if r["split"] == "train"}
    group_to_idx = {g: j for j, g in enumerate(GROUPS)}
    model_to_idx = {m: j for j, m in enumerate(MODELS_11)}

    y_group_idx = np.array([group_to_idx[req_by_id[it]["provenance"]["irt_operation"]] for it in train_ids], dtype=np.int64)
    group_ids = np.array([str(req_by_id[it]["provenance"]["group_id"]) for it in train_ids], dtype=object)

    # Nạp ma trận kết quả / chi phí / độ trễ của Ô THẬT từ cell_cost_latency.npz (ô thiếu giữ nguyên NaN, KHÔNG điền!)
    ccl = np.load(DATA_DIR / "cell_cost_latency.npz", allow_pickle=False)
    ccl_models = [str(x) for x in ccl["models"].tolist()]
    col_map = np.array([ccl_models.index(m) for m in MODELS_11], dtype=np.int64)

    Y_mat = ccl["pass_mat"][train_row_in_all][:, col_map].astype(np.float64)
    real_mask = ccl["has_real_cell"][train_row_in_all][:, col_map].astype(bool)
    cost_mat = ccl["cost_usd_mat"][train_row_in_all][:, col_map].astype(np.float64)
    lat_mat = ccl["latency_s_mat"][train_row_in_all][:, col_map].astype(np.float64)

    # Tập con câu train có đủ 11/11 ô thật (1.987 câu) dùng để tính APGR OOF công bằng trên ô thật 100%
    complete_11_mask = np.all(real_mask, axis=1)
    assert int(complete_11_mask.sum()) == 1987, f"Kỳ vọng 1987 câu train đủ 11 ô thật, nhận được {int(complete_11_mask.sum())}"

    cost_table = json.loads((DATA_DIR / "cost_latency_table.json").read_text(encoding="utf-8"))
    order_cheap = list(cost_table["order_cheap_to_expensive_12"])

    # Nạp 5 file irt_folds
    irt_folds = {}
    theta_by_fold = {}
    theta_oof = np.full((N, len(MODELS_11), len(GROUPS)), np.nan, dtype=np.float64)
    for k in range(5):
        fobj = json.loads((IRT_FOLDS_DIR / f"fold_{k}.json").read_text(encoding="utf-8"))
        irt_folds[k] = fobj
        th_mat = np.empty((len(MODELS_11), len(GROUPS)), dtype=np.float64)
        for mj, m in enumerate(MODELS_11):
            for gj, g in enumerate(GROUPS):
                th_mat[mj, gj] = float(fobj["theta"][m][g])
        theta_by_fold[k] = th_mat
        theta_oof[fold_arr == k] = th_mat

    df_feat = pd.read_parquet(DATA_DIR / "features_v1.parquet").set_index("id").loc[train_ids]

    # Pre-generate 200 bootstrap item index draws (seed=42) dùng chung cho mọi cấu hình
    rng_boot = np.random.default_rng(42)
    boot_indices = rng_boot.integers(0, N, size=(200, N), dtype=np.int64)

    ctx = {
        "train_ids": train_ids,
        "train_row_in_all": train_row_in_all,
        "fold_arr": fold_arr,
        "y_group_idx": y_group_idx,
        "group_ids": group_ids,
        "Y_mat": Y_mat,
        "real_mask": real_mask,
        "complete_11_mask": complete_11_mask,
        "cost_mat": cost_mat,
        "lat_mat": lat_mat,
        "order_cheap": order_cheap,
        "model_to_idx": model_to_idx,
        "irt_folds": irt_folds,
        "theta_by_fold": theta_by_fold,
        "theta_oof": theta_oof,
        "df_feat": df_feat,
        "boot_indices": boot_indices,
    }
    _STATE_CACHE["ctx"] = ctx
    return ctx


def load_train_emb(emb_cfg: str) -> tuple[np.ndarray, dict[str, Any]]:
    ctx = get_train_context()
    npy_p = EMB_DIR / f"{emb_cfg}.npy"
    meta_p = EMB_DIR / f"{emb_cfg}.meta.json"
    if not npy_p.exists():
        raise FileNotFoundError(f"Chưa có embedding {npy_p}")
    arr = np.load(npy_p, mmap_mode="r")
    emb = np.array(arr[ctx["train_row_in_all"]], dtype=np.float32, copy=True)
    del arr
    meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
    return emb, meta


def make_inner_indices(fold_k: int, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Tách 80% outer-train của fold_k thành ~90% inner_train và ~10% inner_val theo group_id."""
    ctx = get_train_context()
    outer_tr = np.where(ctx["fold_arr"] != fold_k)[0]
    y_sub = ctx["y_group_idx"][outer_tr]
    g_sub = ctx["group_ids"][outer_tr]
    sgkf = StratifiedGroupKFold(n_splits=10, shuffle=True, random_state=seed + int(fold_k))
    tr_rel, va_rel = next(sgkf.split(np.zeros(len(outer_tr)), y_sub, g_sub))
    return outer_tr[tr_rel], outer_tr[va_rel]


# ---------------------------------------------------------------------------
# Đặc trưng C5 (k=10 láng giềng gần nhất trong cùng fold train, không lấy chính nó)
# ---------------------------------------------------------------------------

def compute_knn_c5_for_split(
    emb_all: np.ndarray,
    ref_idx: np.ndarray,
    query_idx: np.ndarray,
    fold_irt_items: dict[str, Any],
    train_ids: list[str],
    y_group_idx: np.ndarray,
    k_nn: int = 10,
) -> np.ndarray:
    """Tính 13 đặc trưng láng giềng gần C5 cho query_idx chỉ từ kho ref_idx (không lấy chính câu đó)."""
    # L2-normalize bản sao để tính cosine chuẩn xác kể cả cho B3 (nối 2 vector)
    ref_v = emb_all[ref_idx].astype(np.float32, copy=True)
    ref_v /= np.maximum(np.linalg.norm(ref_v, axis=1, keepdims=True), 1e-9)
    q_v = emb_all[query_idx].astype(np.float32, copy=True)
    q_v /= np.maximum(np.linalg.norm(q_v, axis=1, keepdims=True), 1e-9)

    ref_b = np.array([float(fold_irt_items[train_ids[i]]["b"]) for i in ref_idx], dtype=np.float64)
    ref_a = np.array([float(fold_irt_items[train_ids[i]]["a"]) for i in ref_idx], dtype=np.float64)
    ref_la = np.array([float(fold_irt_items[train_ids[i]]["log_a"]) for i in ref_idx], dtype=np.float64)
    ref_g = y_group_idx[ref_idx]

    ref_pos_of_global = {int(g_i): pos for pos, g_i in enumerate(ref_idx.tolist())}

    sims = q_v @ ref_v.T  # [Q, R]
    for qi, g_i in enumerate(query_idx.tolist()):
        pos = ref_pos_of_global.get(int(g_i))
        if pos is not None:
            sims[qi, pos] = -1e9  # Không lấy chính câu đó

    top_idx = np.argpartition(-sims, kth=k_nn - 1, axis=1)[:, :k_nn]
    Q = len(query_idx)
    out = np.zeros((Q, len(C5_COLS)), dtype=np.float32)

    for qi in range(Q):
        nb = top_idx[qi]
        s_nb = np.maximum(sims[qi, nb].astype(np.float64), 0.0)
        w_sum = float(s_nb.sum())
        w = (s_nb / w_sum) if w_sum > 1e-9 else np.full(k_nn, 1.0 / k_nn)

        b_nb = ref_b[nb]
        a_nb = ref_a[nb]
        la_nb = ref_la[nb]
        g_nb = ref_g[nb]

        out[qi, 0] = float(np.mean(b_nb))
        out[qi, 1] = float(np.sum(w * b_nb))
        out[qi, 2] = float(np.std(b_nb))
        out[qi, 3] = float(np.mean(a_nb))
        out[qi, 4] = float(np.mean(la_nb))
        out[qi, 5] = float(np.mean(s_nb))
        out[qi, 6] = float(np.max(s_nb))
        for g_c in range(6):
            out[qi, 7 + g_c] = float(np.mean(g_nb == g_c))

    return out


def apply_c4_metadata_blanking(raw_df: pd.DataFrame, blank_mask: np.ndarray) -> pd.DataFrame:
    """Đặt meta.domain='chung' và meta.use_case='khong_ro' trên các dòng có blank_mask=True."""
    df = raw_df.copy()
    for d in KNOWN_DOMAINS:
        col = f"c4_dom_{d}"
        if col in df.columns:
            df.loc[blank_mask, col] = 1.0 if d == "chung" else 0.0
    for u in KNOWN_USE_CASES:
        col = f"c4_uc_{u}"
        if col in df.columns:
            df.loc[blank_mask, col] = 1.0 if u == "khong_ro" else 0.0
    return df


# ---------------------------------------------------------------------------
# Mô hình PyTorch (IRT Joint & Direct 11-head D5)
# ---------------------------------------------------------------------------

class JointIRTPredictor(nn.Module):
    def __init__(
        self,
        in_dim: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
        init_b: float = 0.0,
        init_log_a: float = 0.13,
    ) -> None:
        super().__init__()
        self.hidden_dim = int(hidden_dim)
        if self.hidden_dim > 0:
            self.fc1 = nn.Linear(in_dim, self.hidden_dim)
            self.drop = nn.Dropout(dropout)
            self.head = nn.Linear(self.hidden_dim, 8)
            nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
            nn.init.zeros_(self.fc1.bias)
        else:
            self.fc1 = None
            self.drop = None
            self.head = nn.Linear(in_dim, 8)

        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.zeros_(self.head.bias)
        with torch.no_grad():
            self.head.bias[6] = float(init_b)
            self.head.bias[7] = float(init_log_a)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.fc1 is not None and self.drop is not None:
            h = self.drop(F.gelu(self.fc1(x)))
            out = self.head(h)
        else:
            out = self.head(x)
        return out[:, :6], out[:, 6], out[:, 7].clamp(-2.5, 2.5)


class Direct11Predictor(nn.Module):
    """D5: Mốc đối chứng dự đoán thẳng 11 xác suất model (bỏ qua IRT)."""

    def __init__(self, in_dim: int, hidden_dim: int = 64, dropout: float = 0.2) -> None:
        super().__init__()
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(hidden_dim, len(MODELS_11))
        nn.init.kaiming_normal_(self.fc1.weight, nonlinearity="relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.01)
        nn.init.constant_(self.head.bias, 1.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.drop(F.gelu(self.fc1(x))))


def standardize_and_concat(
    emb_tr: np.ndarray,
    emb_va: np.ndarray,
    feat_tr: np.ndarray,
    feat_va: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    f_tr = feat_tr.astype(np.float64)
    f_va = feat_va.astype(np.float64)
    mean = f_tr.mean(axis=0, keepdims=True)
    std = f_tr.std(axis=0, keepdims=True)
    std = np.where(std > 1e-6, std, 1.0)
    scale = 1.0 / math.sqrt(max(feat_tr.shape[1], 1))

    ftr_s = (np.clip((f_tr - mean) / std, -8.0, 8.0) * scale).astype(np.float32)
    fva_s = (np.clip((f_va - mean) / std, -8.0, 8.0) * scale).astype(np.float32)
    x_tr = np.hstack([emb_tr, ftr_s]).astype(np.float32)
    x_va = np.hstack([emb_va, fva_s]).astype(np.float32)
    return x_tr, x_va, {"mean": mean, "std": std, "scale": scale}


def train_joint_irt_once(
    x_tr: np.ndarray,
    Y_tr: np.ndarray,
    real_tr: np.ndarray,
    y_grp_tr: np.ndarray,
    init_b: float,
    init_la: float,
    theta_k: np.ndarray,
    hidden_dim: int,
    dropout: float,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    x_va: np.ndarray | None = None,
    Y_va: np.ndarray | None = None,
    real_va: np.ndarray | None = None,
    fixed_epochs: int | None = None,
    c4_slice: tuple[int, int] | None = None,
    c4_default_scaled: np.ndarray | None = None,
) -> tuple[JointIRTPredictor, int, float]:
    """Train mạng JointIRTPredictor với BCE chỉ trên ô THẬT + 0.3 * CE nhóm."""
    env_guard.enforce_torch_single_thread()
    torch.manual_seed(seed)
    np.random.seed(seed)

    model = JointIRTPredictor(x_tr.shape[1], hidden_dim=hidden_dim, dropout=dropout, init_b=init_b, init_log_a=init_la)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_t = torch.from_numpy(x_tr)
    Y_t = torch.from_numpy(np.nan_to_num(Y_tr, nan=0.0).astype(np.float32))
    W_t = torch.from_numpy(real_tr.astype(np.float32))  # CHỈ Ô THẬT
    yg_t = torch.from_numpy(y_grp_tr.astype(np.int64))
    th_t = torch.from_numpy(theta_k.astype(np.float32))

    n_tr = X_t.shape[0]
    n_epochs = int(fixed_epochs) if fixed_epochs is not None else int(max_epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_epochs, 10), eta_min=lr * 0.1)

    X_va_t = torch.from_numpy(x_va) if x_va is not None else None
    y_va_vec = Y_va[real_va] if (Y_va is not None and real_va is not None) else None

    c4_def_t = torch.from_numpy(c4_default_scaled.astype(np.float32)) if c4_default_scaled is not None else None

    best_ll = float("inf")
    best_ep = 1
    best_state = None
    no_imp = 0
    gen = torch.Generator().manual_seed(seed)
    rng_drop = np.random.default_rng(seed + 777)

    for ep in range(1, n_epochs + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        for s in range(0, n_tr, batch_size):
            bi = perm[s : s + batch_size]
            xb = X_t[bi]
            # Metadata dropout 20% khi có C4 để bền vững khi client không gửi domain/use_case
            if c4_slice is not None and c4_def_t is not None:
                m_drop = rng_drop.random(len(bi)) < 0.20
                if np.any(m_drop):
                    xb = xb.clone()
                    xb[torch.from_numpy(m_drop), c4_slice[0] : c4_slice[1]] = c4_def_t

            opt.zero_grad()
            lg, bp, lap = model(xb)
            pg = F.softmax(lg, dim=-1)
            ap = torch.exp(lap)
            z = ap[:, None, None] * (th_t[None, :, :] - bp[:, None, None])
            P_m = torch.bmm(torch.sigmoid(z), pg.unsqueeze(-1)).squeeze(-1).clamp(1e-6, 1.0 - 1e-6)

            wb = W_t[bi]
            yb = Y_t[bi]
            bce = -(yb * torch.log(P_m) + (1.0 - yb) * torch.log(1.0 - P_m))
            loss_bce = (bce * wb).sum() / wb.sum().clamp(min=1.0)
            loss_ce = F.cross_entropy(lg, yg_t[bi])
            loss = loss_bce + 0.3 * loss_ce
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if X_va_t is not None and real_va is not None and y_va_vec is not None and (ep % 2 == 0 or ep == n_epochs):
            model.eval()
            with torch.no_grad():
                lg_v, b_v, la_v = model(X_va_t)
                pg_v = F.softmax(lg_v, dim=-1)
                z_v = torch.exp(la_v)[:, None, None] * (th_t[None, :, :] - b_v[:, None, None])
                P_v = torch.bmm(torch.sigmoid(z_v), pg_v.unsqueeze(-1)).squeeze(-1).numpy()
                q_v = np.clip(P_v[real_va], 1e-6, 1.0 - 1e-6)
                ll_v = float(-np.mean(y_va_vec * np.log(q_v) + (1.0 - y_va_vec) * np.log(1.0 - q_v)))
            if ll_v < best_ll - 1e-5:
                best_ll = ll_v
                best_ep = ep
                best_state = {ks: vs.detach().clone() for ks, vs in model.state_dict().items()}
                no_imp = 0
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    return model, best_ep, best_ll


def p_from_irt_heads(pg: np.ndarray, b: np.ndarray, log_a: np.ndarray, theta_3d: np.ndarray) -> np.ndarray:
    a = np.exp(np.clip(log_a, -10.0, 10.0))
    z = a[:, None, None] * (theta_3d - b[:, None, None])
    sig = scipy.special.expit(z)
    pg_norm = pg / np.maximum(pg.sum(axis=1, keepdims=True), 1e-12)
    return np.einsum("ig,img->im", pg_norm, sig)


# ---------------------------------------------------------------------------
# Hiệu chỉnh xác suất chéo theo fold (isotonic vs platt vs temperature)
# ---------------------------------------------------------------------------

def calibrate_cross_fold(P_raw: np.ndarray, method: str = "isotonic") -> np.ndarray:
    ctx = get_train_context()
    fold_arr = ctx["fold_arr"]
    Y_mat = ctx["Y_mat"]
    real_mask = ctx["real_mask"]

    if method == "none":
        return P_raw.copy()

    P_cal = np.full_like(P_raw, np.nan, dtype=np.float64)
    for k in range(5):
        tr_r = (fold_arr != k) & (fold_arr >= 0)  # 2026-12-08: fold=-1 (Y luôn train) không có dự đoán OOF
        va_r = fold_arr == k
        m_tr = real_mask[tr_r]
        p_tr = np.clip(P_raw[tr_r][m_tr], 1e-6, 1.0 - 1e-6)
        y_tr = Y_mat[tr_r][m_tr].astype(np.int64)
        p_va = np.clip(P_raw[va_r], 1e-6, 1.0 - 1e-6)

        if method == "isotonic":
            iso = IsotonicRegression(y_min=1e-4, y_max=1.0 - 1e-4, out_of_bounds="clip")
            iso.fit(p_tr, y_tr)
            P_cal[va_r] = iso.predict(p_va.ravel()).reshape(p_va.shape)
        elif method == "platt":
            z_tr = scipy.special.logit(p_tr).reshape(-1, 1)
            lr_cal = LogisticRegression(C=1e4, solver="lbfgs")
            lr_cal.fit(z_tr, y_tr)
            z_va = scipy.special.logit(p_va.ravel()).reshape(-1, 1)
            P_cal[va_r] = lr_cal.predict_proba(z_va)[:, 1].reshape(p_va.shape)
        elif method == "temperature":
            z_tr = scipy.special.logit(p_tr)

            def _nll(log_t: float) -> float:
                zz = z_tr * float(np.exp(-log_t))
                return float(np.mean(np.where(y_tr == 1, np.logaddexp(0.0, -zz), np.logaddexp(0.0, zz))))

            res = scipy.optimize.minimize_scalar(_nll, bounds=(-3.0, 3.0), method="bounded")
            T = float(np.exp(res.x))
            P_cal[va_r] = scipy.special.expit(scipy.special.logit(p_va) / T)
        else:
            raise ValueError(f"Unknown calibration method: {method}")
    return P_cal


# ---------------------------------------------------------------------------
# Đánh giá OOF đầy đủ: Log-loss + Bootstrap B=200 CI, AUC, ECE, Group Acc, APGR
# ---------------------------------------------------------------------------

def evaluate_oof_predictions(
    P: np.ndarray,
    p_group: np.ndarray | None,
    emb_meta: dict[str, Any],
    extra_head_ms: float = 0.25,
) -> dict[str, Any]:
    ctx = get_train_context()
    Y_mat = ctx["Y_mat"]
    real_mask = ctx["real_mask"]
    complete_11_mask = ctx["complete_11_mask"]
    cost_mat = ctx["cost_mat"]
    y_grp = ctx["y_group_idx"]
    boot_indices = ctx["boot_indices"]

    # 2026-12-08: mọi chỉ số chỉ tính trên X (câu đủ 12 ô thật); Y không bao giờ được chấm
    real_mask = real_mask & complete_11_mask[:, None]
    # 1. Log-loss trên ô thật + Bootstrap B=200 theo câu
    Q_clip = np.clip(np.nan_to_num(P, nan=0.5), 1e-6, 1.0 - 1e-6)
    Y_zero = np.where(real_mask, Y_mat, 0.0)
    cell_nll = -(Y_zero * np.log(Q_clip) + (1.0 - Y_zero) * np.log(1.0 - Q_clip))
    cell_nll_real = np.where(real_mask, cell_nll, 0.0)
    item_nll_sum = cell_nll_real.sum(axis=1)           # [3560]
    item_n_real = real_mask.sum(axis=1).astype(np.float64)  # [3560]

    ll_point = float(item_nll_sum.sum() / item_n_real.sum())
    boot_draws = item_nll_sum[boot_indices].sum(axis=1) / item_n_real[boot_indices].sum(axis=1)  # [200]
    ci_lo, ci_hi = float(np.percentile(boot_draws, 2.5)), float(np.percentile(boot_draws, 97.5))
    ll_se = float(np.std(boot_draws, ddof=1))

    # 2. AUC & ECE (10 bin) trên 29.767 ô thật
    y_flat = Y_mat[real_mask].astype(np.int64)
    q_flat = Q_clip[real_mask]
    auc_val = float(irt_fit.auc(y_flat, q_flat))

    edges = np.linspace(0.0, 1.0, 11)
    ece_val = 0.0
    n_tot = len(y_flat)
    for b_i in range(10):
        lo, hi = edges[b_i], edges[b_i + 1]
        msk = (q_flat >= lo) & (q_flat <= hi if b_i == 9 else q_flat < hi)
        cnt = int(msk.sum())
        if cnt > 0:
            ece_val += (cnt / n_tot) * abs(float(q_flat[msk].mean()) - float(y_flat[msk].mean()))

    # 3. Độ chính xác đoán nhóm
    grp_acc = None
    if p_group is not None and not np.all(np.isnan(p_group)):
        grp_acc = float(np.mean(np.argmax(p_group[complete_11_mask], axis=1) == y_grp[complete_11_mask]))

    # 4. APGR OOF (apgr_oof_real): CHỈ tính trên 1.987 câu train có đủ 11/11 ô thật, hai mốc rẻ nhất & mạnh nhất cũng tính trên đúng 1.987 câu đó
    order_cheap = ctx["order_cheap"]
    m2i = ctx["model_to_idx"]
    ord_cols = np.array([m2i[m] for m in order_cheap], dtype=np.int64)

    P_ord = P[complete_11_mask][:, ord_cols]
    Y_ord = Y_mat[complete_11_mask][:, ord_cols]
    C_ord = cost_mat[complete_11_mask][:, ord_cols]
    assert P_ord.shape == (1987, len(MODELS_11))
    assert not np.isnan(Y_ord).any() and not np.isnan(C_ord).any(), "Phát hiện NaN trong 1.987 câu đủ 11 ô thật!"

    single_st = {}
    for col, m in enumerate(order_cheap):
        single_st[m] = {
            "acc": float(np.mean(Y_ord[:, col])),
            "cost": float(np.mean(C_ord[:, col])),
        }
    cheap_m = min(order_cheap, key=lambda m: (single_st[m]["cost"], m))
    strong_m = max(order_cheap, key=lambda m: (single_st[m]["acc"], -single_st[m]["cost"]))
    c0, a0 = single_st[cheap_m]["cost"], single_st[cheap_m]["acc"]
    c1, a1 = single_st[strong_m]["cost"], single_st[strong_m]["acc"]

    fb_col = np.argmax(P_ord, axis=1)
    rows_idx = np.arange(len(P_ord))
    sweep_pts: list[tuple[float, float]] = []
    for tau in TAUS_SWEEP:
        ge = P_ord >= tau
        has = np.any(ge, axis=1)
        ch = np.where(has, np.argmax(ge, axis=1), fb_col)
        acc_t = float(np.mean(Y_ord[rows_idx, ch]))
        cost_t = float(np.mean(C_ord[rows_idx, ch]))
        sweep_pts.append((cost_t, acc_t))
    apgr_real, _ = EVAL_MOD.apgr(sweep_pts, c0, c1, a0, a1)

    b1t = emb_meta.get("bench_1thread", {})
    p50_ms = round(float(b1t.get("p50_ms", 0.0)) + extra_head_ms, 2) if b1t else None
    p95_ms = round(float(b1t.get("p95_ms", 0.0)) + extra_head_ms, 2) if b1t else None
    ram_mb = round(float(b1t.get("ram_peak_mb", emb_meta.get("peak_ram_mb", 0.0))), 1) if (b1t or emb_meta) else None

    return {
        "log_loss": ll_point,
        "ll_se": ll_se,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "boot_draws": boot_draws,
        "auc": auc_val,
        "ece": float(ece_val),
        "group_acc": grp_acc,
        "apgr_oof_real": float(apgr_real),
        "n_apgr_items_complete11": int(len(P_ord)),
        "p50_ms": p50_ms,
        "p95_ms": p95_ms,
        "peak_ram_mb": ram_mb,
    }


# ---------------------------------------------------------------------------
# Chạy 5-fold CV cho một cấu hình cụ thể
# ---------------------------------------------------------------------------

def build_fold_feature_matrices(
    emb: np.ndarray,
    tr_idx: np.ndarray,
    va_idx: np.ndarray,
    fold_k: int,
    feat_groups: list[str],
    val_blank_c4_mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    ctx = get_train_context()
    df_feat = ctx["df_feat"]

    cols = list(V1_31_COLS)
    for fg in feat_groups:
        if fg in FEAT_GROUP_MAP:
            cols.extend(FEAT_GROUP_MAP[fg])

    raw_tr = df_feat.iloc[tr_idx][cols].to_numpy(dtype=np.float64)
    if val_blank_c4_mask is not None and "C4" in feat_groups:
        df_va = apply_c4_metadata_blanking(df_feat.iloc[va_idx], val_blank_c4_mask)
        raw_va = df_va[cols].to_numpy(dtype=np.float64)
    else:
        raw_va = df_feat.iloc[va_idx][cols].to_numpy(dtype=np.float64)

    f_tr = transform_feature_matrix(raw_tr, cols)
    f_va = transform_feature_matrix(raw_va, cols)
    all_cols = list(cols)

    if "C5" in feat_groups:
        fk_items = ctx["irt_folds"][fold_k]["items"]
        c5_tr = compute_knn_c5_for_split(emb, tr_idx, tr_idx, fk_items, ctx["train_ids"], ctx["y_group_idx"], k_nn=10)
        c5_va = compute_knn_c5_for_split(emb, tr_idx, va_idx, fk_items, ctx["train_ids"], ctx["y_group_idx"], k_nn=10)
        f_tr = np.hstack([f_tr, c5_tr]).astype(np.float32)
        f_va = np.hstack([f_va, c5_va]).astype(np.float32)
        all_cols.extend(C5_COLS)

    return f_tr, f_va, all_cols


def run_cv_experiment(
    name: str,
    round_name: str,
    description: str,
    emb_cfg: str,
    feat_groups: list[str],
    head_type: str = "mlp64",
    calibration: str = "isotonic",
    force: bool = False,
) -> dict[str, Any]:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    npz_path = OOF_DIR / f"{name}.npz"
    json_path = OOF_DIR / f"{name}.json"

    ctx = get_train_context()
    emb, emb_meta = load_train_emb(emb_cfg)

    if npz_path.exists() and json_path.exists() and not force:
        info = json.loads(json_path.read_text(encoding="utf-8"))
        ap_v = info.get("apgr_oof_real", info.get("apgr_oof", float("nan")))
        print(f"[reuse] {name:30s} | LL={info['log_loss']:.4f} [{info['ci95_lo']:.4f}, {info['ci95_hi']:.4f}] | AUC={info['auc']:.4f} | APGR_real={ap_v:.4f}", flush=True)
        return info

    t0 = time.time()
    N = len(ctx["train_ids"])
    fold_arr = ctx["fold_arr"]
    Y_mat = ctx["Y_mat"]
    real_mask = ctx["real_mask"]
    y_grp = ctx["y_group_idx"]

    oof_pg = np.full((N, 6), np.nan, dtype=np.float64)
    oof_b = np.full(N, np.nan, dtype=np.float64)
    oof_la = np.full(N, np.nan, dtype=np.float64)
    oof_P_raw = np.zeros((N, len(MODELS_11)), dtype=np.float64)
    chosen_hps: list[dict[str, Any]] = []

    if head_type in ("mlp64", "mlp256", "linear"):
        hidden_dim = 64 if head_type == "mlp64" else (256 if head_type == "mlp256" else 0)
        dropout = 0.30 if head_type == "mlp256" else 0.20
        hp_grid = (
            [(1e-2, 1e-3), (1e-2, 1e-2), (2.5e-2, 3e-3)]
            if hidden_dim == 0
            else [(1.5e-3, 1e-3), (3e-3, 1e-3), (3e-3, 1e-2)]
        )

        for k in range(5):
            fk_items = ctx["irt_folds"][k]["items"]
            theta_k = ctx["theta_by_fold"][k]
            in_tr, in_va = make_inner_indices(k, seed=42)

            f_itr, f_iva, col_names = build_fold_feature_matrices(emb, in_tr, in_va, k, feat_groups)
            x_itr, x_iva, sc_in = standardize_and_concat(emb[in_tr], emb[in_va], f_itr, f_iva)

            c4_sl, c4_def = _get_c4_dropout_vector(emb.shape[1], col_names, sc_in) if "C4" in feat_groups else (None, None)

            init_b = float(np.mean([fk_items[ctx["train_ids"][i]]["b"] for i in in_tr]))
            init_la = float(np.mean([fk_items[ctx["train_ids"][i]]["log_a"] for i in in_tr]))

            best_ll = float("inf")
            best_hp = None
            for lr_v, wd_v in hp_grid:
                _, ep_v, ll_v = train_joint_irt_once(
                    x_tr=x_itr,
                    Y_tr=Y_mat[in_tr],
                    real_tr=real_mask[in_tr],
                    y_grp_tr=y_grp[in_tr],
                    init_b=init_b,
                    init_la=init_la,
                    theta_k=theta_k,
                    hidden_dim=hidden_dim,
                    dropout=dropout,
                    lr=lr_v,
                    weight_decay=wd_v,
                    max_epochs=110,
                    patience=9,
                    batch_size=512,
                    seed=4200 + k,
                    x_va=x_iva,
                    Y_va=Y_mat[in_va],
                    real_va=real_mask[in_va],
                    c4_slice=c4_sl,
                    c4_default_scaled=c4_def,
                )
                if ll_v < best_ll:
                    best_ll = ll_v
                    best_hp = {"fold": k, "lr": lr_v, "weight_decay": wd_v, "epochs": ep_v, "in_va_ll": round(ll_v, 5)}

            assert best_hp is not None
            chosen_hps.append(best_hp)

            otr = np.where(fold_arr != k)[0]
            ova = np.where(fold_arr == k)[0]
            f_otr, f_ova, col_names_o = build_fold_feature_matrices(emb, otr, ova, k, feat_groups)
            x_otr, x_ova, sc_out = standardize_and_concat(emb[otr], emb[ova], f_otr, f_ova)
            c4_sl_o, c4_def_o = _get_c4_dropout_vector(emb.shape[1], col_names_o, sc_out) if "C4" in feat_groups else (None, None)

            m_full, _, _ = train_joint_irt_once(
                x_tr=x_otr,
                Y_tr=Y_mat[otr],
                real_tr=real_mask[otr],
                y_grp_tr=y_grp[otr],
                init_b=float(np.mean([fk_items[ctx["train_ids"][i]]["b"] for i in otr])),
                init_la=float(np.mean([fk_items[ctx["train_ids"][i]]["log_a"] for i in otr])),
                theta_k=theta_k,
                hidden_dim=hidden_dim,
                dropout=dropout,
                lr=best_hp["lr"],
                weight_decay=best_hp["weight_decay"],
                max_epochs=best_hp["epochs"],
                patience=best_hp["epochs"] + 5,
                batch_size=512,
                seed=4250 + k,
                fixed_epochs=best_hp["epochs"],
                c4_slice=c4_sl_o,
                c4_default_scaled=c4_def_o,
            )
            with torch.no_grad():
                lg_o, b_o, la_o = m_full(torch.from_numpy(x_ova))
                oof_pg[ova] = F.softmax(lg_o, dim=-1).numpy().astype(np.float64)
                oof_b[ova] = b_o.numpy().astype(np.float64)
                oof_la[ova] = la_o.numpy().astype(np.float64)

        oof_P_raw = p_from_irt_heads(oof_pg, oof_b, oof_la, ctx["theta_oof"])
        extra_head_ms = 0.25 if head_type != "mlp256" else 0.55

    elif head_type == "lightgbm_pca64":
        import lightgbm as lgb

        for k in range(5):
            fk_items = ctx["irt_folds"][k]["items"]
            otr = np.where(fold_arr != k)[0]
            ova = np.where(fold_arr == k)[0]
            in_tr, in_va = make_inner_indices(k, seed=42)

            # PCA 64 chiều fit nghiêm ngặt trên emb[otr] (và inner trên emb[in_tr])
            pca_in = PCA(n_components=64, random_state=42 + k)
            e_itr = pca_in.fit_transform(emb[in_tr])
            e_iva = pca_in.transform(emb[in_va])
            f_itr, f_iva, _ = build_fold_feature_matrices(emb, in_tr, in_va, k, feat_groups)
            x_itr = np.hstack([e_itr, f_itr]).astype(np.float32)
            x_iva = np.hstack([e_iva, f_iva]).astype(np.float32)

            b_itr = np.array([float(fk_items[ctx["train_ids"][i]]["b"]) for i in in_tr])
            b_iva = np.array([float(fk_items[ctx["train_ids"][i]]["b"]) for i in in_va])
            la_itr = np.array([float(fk_items[ctx["train_ids"][i]]["log_a"]) for i in in_tr])
            la_iva = np.array([float(fk_items[ctx["train_ids"][i]]["log_a"]) for i in in_va])

            clf_i = lgb.LGBMClassifier(
                objective="multiclass", num_class=6, n_estimators=400, learning_rate=0.05,
                num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                n_jobs=1, random_state=42 + k, verbose=-1,
            )
            clf_i.fit(x_itr, y_grp[in_tr], eval_set=[(x_iva, y_grp[in_va])], callbacks=[lgb.early_stopping(25, verbose=False)])
            n_est_g = max(int(clf_i.best_iteration_ or 80), 20)

            rb_i = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=142 + k, verbose=-1,
            )
            rb_i.fit(x_itr, b_itr, eval_set=[(x_iva, b_iva)], callbacks=[lgb.early_stopping(25, verbose=False)])
            n_est_b = max(int(rb_i.best_iteration_ or 80), 20)

            ra_i = lgb.LGBMRegressor(
                n_estimators=400, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=242 + k, verbose=-1,
            )
            ra_i.fit(x_itr, la_itr, eval_set=[(x_iva, la_iva)], callbacks=[lgb.early_stopping(25, verbose=False)])
            n_est_a = max(int(ra_i.best_iteration_ or 60), 15)

            chosen_hps.append({"fold": k, "n_est_g": n_est_g, "n_est_b": n_est_b, "n_est_a": n_est_a})

            # Refit trên toàn bộ outer_tr
            pca_out = PCA(n_components=64, random_state=42 + k)
            e_otr = pca_out.fit_transform(emb[otr])
            e_ova = pca_out.transform(emb[ova])
            f_otr, f_ova, _ = build_fold_feature_matrices(emb, otr, ova, k, feat_groups)
            x_otr = np.hstack([e_otr, f_otr]).astype(np.float32)
            x_ova = np.hstack([e_ova, f_ova]).astype(np.float32)

            b_otr = np.array([float(fk_items[ctx["train_ids"][i]]["b"]) for i in otr])
            la_otr = np.array([float(fk_items[ctx["train_ids"][i]]["log_a"]) for i in otr])

            clf_o = lgb.LGBMClassifier(
                objective="multiclass", num_class=6, n_estimators=n_est_g, learning_rate=0.05,
                num_leaves=31, min_child_samples=20, subsample=0.8, colsample_bytree=0.8,
                n_jobs=1, random_state=42 + k, verbose=-1,
            ).fit(x_otr, y_grp[otr])
            rb_o = lgb.LGBMRegressor(
                n_estimators=n_est_b, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=142 + k, verbose=-1,
            ).fit(x_otr, b_otr)
            ra_o = lgb.LGBMRegressor(
                n_estimators=n_est_a, learning_rate=0.05, num_leaves=31, min_child_samples=20,
                subsample=0.8, colsample_bytree=0.8, n_jobs=1, random_state=242 + k, verbose=-1,
            ).fit(x_otr, la_otr)

            oof_pg[ova] = clf_o.predict_proba(x_ova)
            oof_b[ova] = rb_o.predict(x_ova)
            oof_la[ova] = np.clip(ra_o.predict(x_ova), -2.5, 2.5)

        oof_P_raw = p_from_irt_heads(oof_pg, oof_b, oof_la, ctx["theta_oof"])
        extra_head_ms = 1.20

    elif head_type == "direct11":
        for k in range(5):
            in_tr, in_va = make_inner_indices(k, seed=42)
            f_itr, f_iva, _ = build_fold_feature_matrices(emb, in_tr, in_va, k, feat_groups)
            x_itr, x_iva, _ = standardize_and_concat(emb[in_tr], emb[in_va], f_itr, f_iva)

            best_ll, best_hp = float("inf"), None
            for lr_v, wd_v in [(1.5e-3, 1e-3), (3e-3, 1e-3), (3e-3, 1e-2)]:
                _, ep_v, ll_v = _train_direct11_once(
                    x_itr, Y_mat[in_tr], real_mask[in_tr], lr_v, wd_v, 110, 9, 512, 4300 + k,
                    x_va=x_iva, Y_va=Y_mat[in_va], real_va=real_mask[in_va],
                )
                if ll_v < best_ll:
                    best_ll = ll_v
                    best_hp = {"fold": k, "lr": lr_v, "weight_decay": wd_v, "epochs": ep_v}
            assert best_hp is not None
            chosen_hps.append(best_hp)

            otr = np.where(fold_arr != k)[0]
            ova = np.where(fold_arr == k)[0]
            f_otr, f_ova, _ = build_fold_feature_matrices(emb, otr, ova, k, feat_groups)
            x_otr, x_ova, _ = standardize_and_concat(emb[otr], emb[ova], f_otr, f_ova)
            m_d, _, _ = _train_direct11_once(
                x_otr, Y_mat[otr], real_mask[otr], best_hp["lr"], best_hp["weight_decay"],
                best_hp["epochs"], best_hp["epochs"] + 5, 512, 4350 + k, fixed_epochs=best_hp["epochs"],
            )
            with torch.no_grad():
                oof_P_raw[ova] = torch.sigmoid(m_d(torch.from_numpy(x_ova))).numpy().astype(np.float64)
        extra_head_ms = 0.25
    else:
        raise ValueError(f"Unknown head_type: {head_type}")

    P_cal = calibrate_cross_fold(oof_P_raw, method=calibration)
    ev = evaluate_oof_predictions(P_cal, oof_pg, emb_meta, extra_head_ms=extra_head_ms)
    train_s = round(time.time() - t0, 2)

    np.savez_compressed(
        npz_path,
        item_ids=np.asarray(ctx["train_ids"], dtype="U64"),
        fold=fold_arr,
        P=P_cal.astype(np.float32),
        P_raw=oof_P_raw.astype(np.float32),
        p_group=oof_pg.astype(np.float32),
        b=oof_b.astype(np.float32),
        log_a=oof_la.astype(np.float32),
        boot_draws=ev["boot_draws"].astype(np.float64),
    )

    eligible_irt = head_type != "direct11"
    record = {
        "name": name,
        "round": round_name,
        "description": description,
        "emb_cfg": emb_cfg,
        "feat_groups": feat_groups,
        "head_type": head_type,
        "calibration": calibration,
        "eligible_irt": eligible_irt,
        "log_loss": ev["log_loss"],
        "ll_se": ev["ll_se"],
        "ci95_lo": ev["ci95_lo"],
        "ci95_hi": ev["ci95_hi"],
        "auc": ev["auc"],
        "ece": ev["ece"],
        "group_acc": ev["group_acc"],
        "apgr_oof_real": ev["apgr_oof_real"],
        "n_apgr_items_complete11": ev["n_apgr_items_complete11"],
        "p50_ms": ev["p50_ms"],
        "p95_ms": ev["p95_ms"],
        "peak_ram_mb": ev["peak_ram_mb"],
        "train_time_s": train_s,
        "chosen_hparams": chosen_hps,
    }
    json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")
    g_str = f"{record['group_acc']*100:.2f}%" if record["group_acc"] is not None else "N/A"
    print(
        f"[done]  {name:30s} | LL={record['log_loss']:.4f} [{record['ci95_lo']:.4f}, {record['ci95_hi']:.4f}] | "
        f"AUC={record['auc']:.4f} | ECE={record['ece']:.4f} | Grp={g_str} | APGR_real={record['apgr_oof_real']:.4f} | "
        f"p50/p95={record['p50_ms']}/{record['p95_ms']}ms | {train_s:.1f}s",
        flush=True,
    )

    # Nếu là C4_metadata ở vòng C, tự động chạy thêm bài kiểm bỏ trống 30% domain/use_case ở lúc suy luận
    if name == "C4_metadata":
        _run_c4_drop30_check(emb, emb_meta, feat_groups, hidden_dim=64, dropout=0.20, chosen_hps=chosen_hps, calibration=calibration)

    return record


def _get_c4_dropout_vector(
    emb_dim: int,
    col_names: list[str],
    scaler: dict[str, Any],
) -> tuple[tuple[int, int] | None, np.ndarray | None]:
    c4_indices = [i for i, c in enumerate(col_names) if c in C4_COLS]
    if not c4_indices:
        return None, None
    start_i, end_i = c4_indices[0], c4_indices[-1] + 1
    assert end_i - start_i == len(C4_COLS)
    raw_def = np.zeros(len(C4_COLS), dtype=np.float64)
    for idx_c, cname in enumerate(col_names[start_i:end_i]):
        if cname in ("c4_dom_chung", "c4_uc_khong_ro"):
            raw_def[idx_c] = 1.0
    m_sub = scaler["mean"][0, start_i:end_i]
    s_sub = scaler["std"][0, start_i:end_i]
    scaled = np.clip((raw_def - m_sub) / s_sub, -8.0, 8.0) * scaler["scale"]
    return (emb_dim + start_i, emb_dim + end_i), scaled.astype(np.float32)


def _run_c4_drop30_check(
    emb: np.ndarray,
    emb_meta: dict[str, Any],
    feat_groups: list[str],
    hidden_dim: int,
    dropout: float,
    chosen_hps: list[dict[str, Any]],
    calibration: str,
) -> None:
    """Kiểm tra bắt buộc của C4: bỏ trống meta.domain & meta.use_case ở 30% câu khi suy luận."""
    ctx = get_train_context()
    N = len(ctx["train_ids"])
    fold_arr = ctx["fold_arr"]
    Y_mat = ctx["Y_mat"]
    real_mask = ctx["real_mask"]
    y_grp = ctx["y_group_idx"]

    rng = np.random.default_rng(42)
    blank_all = rng.random(N) < 0.30

    oof_pg = np.zeros((N, 6), dtype=np.float64)
    oof_b = np.zeros(N, dtype=np.float64)
    oof_la = np.zeros(N, dtype=np.float64)

    for k in range(5):
        hp = chosen_hps[k]
        fk_items = ctx["irt_folds"][k]["items"]
        theta_k = ctx["theta_by_fold"][k]
        otr = np.where(fold_arr != k)[0]
        ova = np.where(fold_arr == k)[0]

        f_otr, f_ova_blank, col_names_o = build_fold_feature_matrices(
            emb, otr, ova, k, feat_groups, val_blank_c4_mask=blank_all[ova]
        )
        x_otr, x_ova_b, sc_out = standardize_and_concat(emb[otr], emb[ova], f_otr, f_ova_blank)
        c4_sl_o, c4_def_o = _get_c4_dropout_vector(emb.shape[1], col_names_o, sc_out)

        m_full, _, _ = train_joint_irt_once(
            x_tr=x_otr, Y_tr=Y_mat[otr], real_tr=real_mask[otr], y_grp_tr=y_grp[otr],
            init_b=float(np.mean([fk_items[ctx["train_ids"][i]]["b"] for i in otr])),
            init_la=float(np.mean([fk_items[ctx["train_ids"][i]]["log_a"] for i in otr])),
            theta_k=theta_k, hidden_dim=hidden_dim, dropout=dropout,
            lr=hp["lr"], weight_decay=hp["weight_decay"],
            max_epochs=hp["epochs"], patience=hp["epochs"] + 5, batch_size=512,
            seed=4250 + k, fixed_epochs=hp["epochs"],
            c4_slice=c4_sl_o, c4_default_scaled=c4_def_o,
        )
        with torch.no_grad():
            lg_o, b_o, la_o = m_full(torch.from_numpy(x_ova_b))
            oof_pg[ova] = F.softmax(lg_o, dim=-1).numpy().astype(np.float64)
            oof_b[ova] = b_o.numpy().astype(np.float64)
            oof_la[ova] = la_o.numpy().astype(np.float64)

    P_raw = p_from_irt_heads(oof_pg, oof_b, oof_la, ctx["theta_oof"])
    P_cal = calibrate_cross_fold(P_raw, method=calibration)
    ev = evaluate_oof_predictions(P_cal, oof_pg, emb_meta)

    name = "C4_metadata_blank30pct_check"
    np.savez_compressed(
        OOF_DIR / f"{name}.npz",
        item_ids=np.asarray(ctx["train_ids"], dtype="U64"),
        fold=fold_arr,
        P=P_cal.astype(np.float32),
        P_raw=P_raw.astype(np.float32),
        p_group=oof_pg.astype(np.float32),
        b=oof_b.astype(np.float32),
        log_a=oof_la.astype(np.float32),
        boot_draws=ev["boot_draws"].astype(np.float64),
    )
    rec = {
        "name": name,
        "round": "C_check",
        "description": "Kiểm tra độ bền C4 khi 30% request không gửi meta.domain/meta.use_case",
        "emb_cfg": emb_meta.get("cfg", ""),
        "feat_groups": feat_groups,
        "head_type": "mlp64",
        "calibration": calibration,
        "eligible_irt": False,
        "log_loss": ev["log_loss"],
        "ll_se": ev["ll_se"],
        "ci95_lo": ev["ci95_lo"],
        "ci95_hi": ev["ci95_hi"],
        "auc": ev["auc"],
        "ece": ev["ece"],
        "group_acc": ev["group_acc"],
        "apgr_oof_real": ev["apgr_oof_real"],
        "n_apgr_items_complete11": ev["n_apgr_items_complete11"],
        "p50_ms": ev["p50_ms"],
        "p95_ms": ev["p95_ms"],
        "peak_ram_mb": ev["peak_ram_mb"],
        "train_time_s": 0.0,
    }
    (OOF_DIR / f"{name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[check] {name:30s} | LL={rec['log_loss']:.4f} [{rec['ci95_lo']:.4f}, {rec['ci95_hi']:.4f}] | AUC={rec['auc']:.4f} | APGR_real={rec['apgr_oof_real']:.4f}", flush=True)


def _train_direct11_once(
    x_tr: np.ndarray,
    Y_tr: np.ndarray,
    real_tr: np.ndarray,
    lr: float,
    weight_decay: float,
    max_epochs: int,
    patience: int,
    batch_size: int,
    seed: int,
    x_va: np.ndarray | None = None,
    Y_va: np.ndarray | None = None,
    real_va: np.ndarray | None = None,
    fixed_epochs: int | None = None,
) -> tuple[Direct11Predictor, int, float]:
    env_guard.enforce_torch_single_thread()
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = Direct11Predictor(x_tr.shape[1], hidden_dim=64, dropout=0.2)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)

    X_t = torch.from_numpy(x_tr)
    Y_t = torch.from_numpy(np.nan_to_num(Y_tr, nan=0.0).astype(np.float32))
    W_t = torch.from_numpy(real_tr.astype(np.float32))
    n_tr = X_t.shape[0]
    n_ep = int(fixed_epochs) if fixed_epochs is not None else int(max_epochs)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(n_ep, 10), eta_min=lr * 0.1)

    X_va_t = torch.from_numpy(x_va) if x_va is not None else None
    y_va_vec = Y_va[real_va] if (Y_va is not None and real_va is not None) else None

    best_ll, best_ep, best_st, no_imp = float("inf"), 1, None, 0
    gen = torch.Generator().manual_seed(seed)

    for ep in range(1, n_ep + 1):
        model.train()
        perm = torch.randperm(n_tr, generator=gen)
        for s in range(0, n_tr, batch_size):
            bi = perm[s : s + batch_size]
            opt.zero_grad()
            logits = model(X_t[bi])
            bce = F.binary_cross_entropy_with_logits(logits, Y_t[bi], reduction="none")
            wb = W_t[bi]
            loss = (bce * wb).sum() / wb.sum().clamp(min=1.0)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
        sched.step()

        if X_va_t is not None and real_va is not None and y_va_vec is not None and (ep % 2 == 0 or ep == n_ep):
            model.eval()
            with torch.no_grad():
                pv = torch.sigmoid(model(X_va_t)).numpy()
                qv = np.clip(pv[real_va], 1e-6, 1.0 - 1e-6)
                ll_v = float(-np.mean(y_va_vec * np.log(qv) + (1.0 - y_va_vec) * np.log(1.0 - qv)))
            if ll_v < best_ll - 1e-5:
                best_ll, best_ep, no_imp = ll_v, ep, 0
                best_st = {ks: vs.detach().clone() for ks, vs in model.state_dict().items()}
            else:
                no_imp += 1
                if no_imp >= patience:
                    break

    if best_st is not None:
        model.load_state_dict(best_st)
    model.eval()
    return model, best_ep, best_ll


# ---------------------------------------------------------------------------
# Tổ chức 4 vòng A -> B -> C -> D và xuất bảng CSV
# ---------------------------------------------------------------------------

def run_round_a(force: bool = False) -> dict[str, Any]:
    print("\n================ VÒNG A: MODEL EMBEDDING ================", flush=True)
    candidates = [
        ("A1_C0_e5_base", "A1_e5_base", "e5_base", "C0 / A1: intfloat/multilingual-e5-base (512 tok) + 31 đặc trưng v1 + MLP-64 + isotonic"),
        ("A2_e5_small", "A2_e5_small", "e5_small", "A2: intfloat/multilingual-e5-small (512 tok) + 31 đặc trưng v1 + MLP-64 + isotonic"),
        ("A3_gte_base", "A3_gte_base", "gte_base", "A3: Alibaba-NLP/gte-multilingual-base (8192 tok) + 31 đặc trưng v1 + MLP-64 + isotonic"),
        ("A4_bge_m3", "A4_bge_m3", "bge_m3", "A4: BAAI/bge-m3 (8192 tok) + 31 đặc trưng v1 + MLP-64 + isotonic"),
    ]
    results = []
    for exp_name, emb_cfg, model_key, desc in candidates:
        skip_p = EMB_DIR / f"{emb_cfg}.SKIPPED"
        done_p = EMB_DIR / f"{emb_cfg}.DONE"
        if skip_p.exists():
            sk = json.loads(skip_p.read_text(encoding="utf-8"))
            print(f"[skip]  {exp_name:30s} | Bỏ qua: {sk.get('reason')}", flush=True)
            rec = {
                "name": exp_name,
                "round": "A",
                "description": f"{desc} [BỎ QUA: {sk.get('reason')}]",
                "emb_cfg": emb_cfg,
                "model_key": model_key,
                "skipped": True,
                "skip_reason": sk.get("reason"),
                "p50_ms": sk.get("bench_1thread", {}).get("p50_ms"),
                "p95_ms": sk.get("bench_1thread", {}).get("p95_ms"),
                "peak_ram_mb": sk.get("bench_1thread", {}).get("ram_peak_mb") or sk.get("pilot_50", {}).get("pilot_peak_ram_mb"),
            }
            (OOF_DIR / f"{exp_name}.json").write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
            continue
        if not done_p.exists():
            raise FileNotFoundError(f"Embedding {emb_cfg} chưa chạy xong!")
        rec = run_cv_experiment(exp_name, "A", desc, emb_cfg, feat_groups=[], head_type="mlp64", calibration="isotonic", force=force)
        rec["model_key"] = model_key
        results.append(rec)

    best = min(results, key=lambda r: r["log_loss"])
    print(f">>> Thắng Vòng A (theo log-loss OOF): {best['name']} (model_key={best['model_key']}, LL={best['log_loss']:.4f})", flush=True)
    return best


def run_round_b(best_a: dict[str, Any], force: bool = False) -> dict[str, Any]:
    mk = best_a["model_key"]
    print(f"\n================ VÒNG B: CÁCH ĐƯA VĂN BẢN VÀO EMBEDDING ({mk}) ================", flush=True)
    results = [best_a]  # B1 chính là cấu hình thắng Vòng A
    b_specs = [
        (f"B2_{mk}_headtail", f"B2_{mk}_headtail", f"B2 ({mk}): Nửa token đầu + nửa token cuối + 31 đặc trưng v1 + MLP-64 + isotonic"),
        (f"B3_{mk}_split2", f"B3_{mk}_split2", f"B3 ({mk}): Tách 2 vector nối lại (câu hỏi cuối user + phần còn lại) + 31 đặc trưng v1 + MLP-64 + isotonic"),
        (f"B4_{mk}_chunk", f"B4_{mk}_chunk", f"B4 ({mk}): Chia khúc cả request, trung bình vector các khúc + 31 đặc trưng v1 + MLP-64 + isotonic"),
    ]
    for exp_name, emb_cfg, desc in b_specs:
        if (EMB_DIR / f"{emb_cfg}.SKIPPED").exists():
            sk = json.loads((EMB_DIR / f"{emb_cfg}.SKIPPED").read_text(encoding="utf-8"))
            print(f"[skip]  {exp_name}: {sk.get('reason')}", flush=True)
            continue
        rec = run_cv_experiment(exp_name, "B", desc, emb_cfg, feat_groups=[], head_type="mlp64", calibration="isotonic", force=force)
        results.append(rec)

    best = min(results, key=lambda r: r["log_loss"])
    print(f">>> Thắng Vòng B (theo log-loss OOF): {best['name']} (emb_cfg={best['emb_cfg']}, LL={best['log_loss']:.4f})", flush=True)
    return best


def run_round_c(best_b: dict[str, Any], force: bool = False) -> dict[str, Any]:
    emb_cfg = best_b["emb_cfg"]
    base_ll = best_b["log_loss"]
    print(f"\n================ VÒNG C: ĐẶC TRƯNG THÊM (trên {emb_cfg}, LL gốc={base_ll:.4f}) ================", flush=True)

    c_defs = [
        ("C1_tools", ["C1"], f"C1 ({emb_cfg}): +7 đặc trưng cấu trúc tools (độ sâu schema, tham số lồng/enum, tool_choice)"),
        ("C2_content", ["C2"], f"C2 ({emb_cfg}): +8 dấu hiệu nội dung (số lượng số, inline code, toán/LaTeX, bảng, số câu hỏi)"),
        ("C3_constraints", ["C3"], f"C3 ({emb_cfg}): +6 đặc trưng ràng buộc đề (độ dài, cấm dùng, viết hoa, định dạng, JSON)"),
        ("C4_metadata", ["C4"], f"C4 ({emb_cfg}): +21 one-hot meta.domain & meta.use_case (có dropout metadata 20%)"),
        ("C5_knn10", ["C5"], f"C5 ({emb_cfg}): +13 đặc trưng k=10 láng giềng gần nhất trong fold (TB b, a, phân bố nhóm)"),
    ]
    results = [best_b]
    helpful_groups: list[str] = []
    for exp_name, fgs, desc in c_defs:
        rec = run_cv_experiment(exp_name, "C", desc, emb_cfg, feat_groups=fgs, head_type="mlp64", calibration="isotonic", force=force)
        results.append(rec)
        if rec["log_loss"] < base_ll - 1e-5:
            helpful_groups.extend(fgs)

    print(f"  Các nhóm đặc trưng cải thiện log-loss so với mốc Vòng B ({base_ll:.4f}): {helpful_groups}", flush=True)
    if len(helpful_groups) >= 2:
        comb_name = "C_combined_" + "_".join(helpful_groups)
        comb_desc = f"C_gộp ({emb_cfg}): 31 đặc trưng v1 + gộp các nhóm có ích ({'+'.join(helpful_groups)}) + MLP-64 + isotonic"
        rec_comb = run_cv_experiment(comb_name, "C", comb_desc, emb_cfg, feat_groups=helpful_groups, head_type="mlp64", calibration="isotonic", force=force)
        results.append(rec_comb)

    best = min(results, key=lambda r: r["log_loss"])
    print(f">>> Thắng Vòng C (theo log-loss OOF): {best['name']} (feat_groups={best['feat_groups']}, LL={best['log_loss']:.4f})", flush=True)
    return best


def run_round_d(best_c: dict[str, Any], force: bool = False) -> list[dict[str, Any]]:
    emb_cfg = best_c["emb_cfg"]
    fgs = best_c["feat_groups"]
    fg_label = ("+" + "+".join(fgs)) if fgs else "31_v1"
    print(f"\n================ VÒNG D: PHẦN ĐẦU RA & HIỆU CHỈNH ({emb_cfg}, {fg_label}) ================", flush=True)

    results = [best_c]  # D1_mlp64 + isotonic chính là best_c
    d_specs = [
        ("D2_mlp256_iso", "mlp256", "isotonic", f"D2 ({emb_cfg}, {fg_label}): MLP 256 (dropout 0.3) + isotonic"),
        ("D3_linear_iso", "linear", "isotonic", f"D3 ({emb_cfg}, {fg_label}): Đầu tuyến tính + isotonic"),
        ("D4_lightgbm_pca64_iso", "lightgbm_pca64", "isotonic", f"D4 ({emb_cfg}, {fg_label}): LightGBM trên (PCA-64 embedding + đặc trưng) + isotonic"),
        ("D5_direct11_no_irt_iso", "direct11", "isotonic", f"D5 [Mốc đối chứng, bỏ IRT] ({emb_cfg}, {fg_label}): MLP-64 dự đoán thẳng 11 đầu sigmoid + isotonic"),
    ]
    for exp_name, htype, cal, desc in d_specs:
        rec = run_cv_experiment(exp_name, "D", desc, emb_cfg, feat_groups=fgs, head_type=htype, calibration=cal, force=force)
        results.append(rec)

    # So sánh hiệu chỉnh Platt và Temperature trên đầu IRT tốt nhất của Vòng D
    irt_only = [r for r in results if r["eligible_irt"]]
    best_head_rec = min(irt_only, key=lambda r: r["log_loss"])
    bh = best_head_rec["head_type"]
    for cal_m in ("platt", "temperature"):
        exp_name = f"D_cal_{bh}_{cal_m}"
        desc = f"D_cal ({emb_cfg}, {fg_label}): Đầu {bh} + hiệu chỉnh {cal_m}"
        rec = run_cv_experiment(exp_name, "D", desc, emb_cfg, feat_groups=fgs, head_type=bh, calibration=cal_m, force=force)
        results.append(rec)

    return results


def export_experiments_csv() -> list[dict[str, Any]]:
    OOF_DIR.mkdir(parents=True, exist_ok=True)
    json_files = sorted(OOF_DIR.glob("*.json"))
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in json_files]

    round_order = {"A": 1, "B": 2, "C": 3, "C_check": 4, "D": 5}
    rows.sort(key=lambda r: (round_order.get(r.get("round", "Z"), 9), r.get("log_loss", 999.0), r["name"]))

    valid_irt = [r for r in rows if not r.get("skipped") and r.get("eligible_irt")]
    best_overall = min(valid_irt, key=lambda r: r["log_loss"]) if valid_irt else None
    best_draws = None
    if best_overall and (OOF_DIR / f"{best_overall['name']}.npz").exists():
        best_draws = np.load(OOF_DIR / f"{best_overall['name']}.npz")["boot_draws"]

    csv_path = DATA_DIR / "predictor_experiments.csv"
    fieldnames = [
        "name",
        "round",
        "description",
        "log_loss_with_ci95",
        "log_loss",
        "ci95_lo",
        "ci95_hi",
        "paired_diff_vs_best_ci95",
        "within_best_ci95",
        "auc",
        "ece",
        "group_acc",
        "apgr_oof_real",
        "p50_ms",
        "p95_ms",
        "peak_ram_mb",
        "eligible_irt",
        "meets_ram_2gb",
    ]
    out_rows = []
    for r in rows:
        if r.get("skipped"):
            out_rows.append({
                "name": r["name"],
                "round": r["round"],
                "description": r["description"],
                "log_loss_with_ci95": "SKIPPED",
                "log_loss": "",
                "ci95_lo": "",
                "ci95_hi": "",
                "paired_diff_vs_best_ci95": "",
                "within_best_ci95": False,
                "auc": "",
                "ece": "",
                "group_acc": "",
                "apgr_oof_real": "",
                "p50_ms": r.get("p50_ms", ""),
                "p95_ms": r.get("p95_ms", ""),
                "peak_ram_mb": r.get("peak_ram_mb", ""),
                "eligible_irt": False,
                "meets_ram_2gb": (r.get("peak_ram_mb") or 9999) <= 2048,
            })
            continue

        ll = r["log_loss"]
        lo, hi = r["ci95_lo"], r["ci95_hi"]
        half_w = 0.5 * (hi - lo)
        paired_str = ""
        within_ci = False
        if best_overall is not None:
            within_ci = ll <= best_overall["ci95_hi"] + 1e-12
            npz_p = OOF_DIR / f"{r['name']}.npz"
            if best_draws is not None and npz_p.exists():
                d_cur = np.load(npz_p)["boot_draws"]
                diff_d = d_cur - best_draws
                d_lo, d_hi = float(np.percentile(diff_d, 2.5)), float(np.percentile(diff_d, 97.5))
                paired_str = f"{ll - best_overall['log_loss']:+.4f} [{d_lo:+.4f}, {d_hi:+.4f}]"
                if d_lo <= 0.0:
                    within_ci = True

        p95 = r.get("p95_ms")
        ram = r.get("peak_ram_mb")
        out_rows.append({
            "name": r["name"],
            "round": r["round"],
            "description": r["description"],
            "log_loss_with_ci95": f"{ll:.4f} ± {half_w:.4f} [{lo:.4f}, {hi:.4f}]",
            "log_loss": round(ll, 5),
            "ci95_lo": round(lo, 5),
            "ci95_hi": round(hi, 5),
            "paired_diff_vs_best_ci95": paired_str,
            "within_best_ci95": within_ci,
            "auc": round(r["auc"], 5),
            "ece": round(r["ece"], 5),
            "group_acc": round(r["group_acc"], 5) if r["group_acc"] is not None else "",
            "apgr_oof_real": round(r["apgr_oof_real"], 5),
            "p50_ms": p50 if (p50 := r.get("p50_ms")) is not None else "",
            "p95_ms": p95 if p95 is not None else "",
            "peak_ram_mb": ram if ram is not None else "",
            "eligible_irt": bool(r.get("eligible_irt", True)),
            "meets_ram_2gb": (ram is not None and ram <= 2048.0),
        })

    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(out_rows)
    print(f"\n[export] Đã ghi {csv_path} ({len(out_rows)} cấu hình).", flush=True)
    return out_rows


def recompute_all_oof_metrics() -> list[tuple[str, float, float | None, float, float | None]]:
    """Tính lại chỉ số OOF (đặc biệt apgr_oof_real trên đúng 1.987 câu train đủ 11 ô thật) từ các file oof/*.npz đã lưu."""
    comparisons: list[tuple[str, float, float | None, float, float | None]] = []
    for json_p in sorted(OOF_DIR.glob("*.json")):
        rec = json.loads(json_p.read_text(encoding="utf-8"))
        if rec.get("skipped"):
            continue
        npz_p = OOF_DIR / f"{rec['name']}.npz"
        if not npz_p.exists():
            continue
        old_apgr = rec.get("apgr_oof")
        z = np.load(npz_p)
        P_cal = z["P"].astype(np.float64)
        pg = z["p_group"].astype(np.float64)
        emb_cfg = rec["emb_cfg"]
        meta_p = EMB_DIR / f"{emb_cfg}.meta.json"
        emb_meta = json.loads(meta_p.read_text(encoding="utf-8")) if meta_p.exists() else {}
        ht = rec.get("head_type", "mlp64")
        extra_ms = 1.20 if ht == "lightgbm_pca64" else (0.55 if ht == "mlp256" else 0.25)

        ev = evaluate_oof_predictions(P_cal, pg, emb_meta, extra_head_ms=extra_ms)
        rec.pop("apgr_oof", None)
        rec["log_loss"] = ev["log_loss"]
        rec["ll_se"] = ev["ll_se"]
        rec["ci95_lo"] = ev["ci95_lo"]
        rec["ci95_hi"] = ev["ci95_hi"]
        rec["auc"] = ev["auc"]
        rec["ece"] = ev["ece"]
        rec["group_acc"] = ev["group_acc"]
        rec["apgr_oof_real"] = ev["apgr_oof_real"]
        rec["n_apgr_items_complete11"] = ev["n_apgr_items_complete11"]
        rec["p50_ms"] = ev["p50_ms"]
        rec["p95_ms"] = ev["p95_ms"]
        rec["peak_ram_mb"] = ev["peak_ram_mb"]
        json_p.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
        comparisons.append((rec["name"], ev["log_loss"], old_apgr, ev["apgr_oof_real"], ev["p95_ms"]))
    export_experiments_csv()
    return comparisons


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=["A", "BCD", "export", "recompute-metrics"], required=True)
    ap.add_argument("--best-a-json", type=str, default=None)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()

    if args.stage == "recompute-metrics":
        comps = recompute_all_oof_metrics()
        for nm, ll, old_a, new_a, p95 in comps:
            old_s = f"{old_a:.4f}" if old_a is not None else "N/A"
            print(f"{nm:34s} | LL={ll:.4f} | old_APGR={old_s} -> new_APGR_real={new_a:.4f} | p95={p95}ms", flush=True)
        return

    if args.stage == "A":
        best_a = run_round_a(force=args.force)
        (DATA_DIR / "_best_round_a.json").write_text(json.dumps(best_a, ensure_ascii=False, indent=2), encoding="utf-8")
        export_experiments_csv()
    elif args.stage == "BCD":
        p_a = Path(args.best_a_json) if args.best_a_json else (DATA_DIR / "_best_round_a.json")
        best_a = json.loads(p_a.read_text(encoding="utf-8"))
        # Đảm bảo các embedding Vòng B của model thắng Vòng A đã được tính
        py_exe = str(ROOT / ".venv" / "Scripts" / "python.exe")
        import subprocess

        cmd = [py_exe, str(HERE / "step3_embed.py"), "--round", "B", "--best-model-key", best_a["model_key"]]
        if args.force:
            cmd.append("--force")
        subprocess.run(cmd, check=True)

        best_b = run_round_b(best_a, force=args.force)
        best_c = run_round_c(best_b, force=args.force)
        _ = run_round_d(best_c, force=args.force)
        export_experiments_csv()
    elif args.stage == "export":
        export_experiments_csv()


if __name__ == "__main__":
    main()
