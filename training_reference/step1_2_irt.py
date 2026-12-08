"""Bước 1 & Bước 2: Chuẩn bị ô fit và fit lại IRT trên bộ dữ liệu thống nhất data/gateway/v1.

Quy tắc:
  - Chỉ đọc data/gateway/v1/requests.jsonl (3.865 câu) và data/gateway/v1/matrix.jsonl (34.376 ô).
  - Tuyệt đối không sửa dữ liệu gốc, không ghi gì vào ổ C, torch.set_num_threads(1).
  - Chỉ dùng split='train' (3.560 câu) để fit; split='test' (305 câu) tách riêng hoàn toàn, không điền ô, không fit.
  - Câu dễ = cả 5 model yếu đều có ô thật và pass=True. Với câu dễ ở train mà 6 model mạnh chưa có ô,
    điền pass=1 CHỈ trong bộ nhớ khi fit.
  - 10-fold CV giấu 10% ô THẬT (không chấm trên ô điền) để chọn a_mode ('item' hay 'subtype').
  - Fit chính 12 model trên train; bootstrap B=100 seed=42 theo câu.
  - Astra (chat-gpt-6.2-astra): fit_new_model trên mọi câu train Astra có ô thật (cố định a, b).
  - Ghi data/router/v1/irt_params.json và data/router/v1/irt_fit_analysis.json; so sánh θ với bản fit cũ.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402
import torch  # noqa: E402

env_guard.enforce_torch_single_thread()

sys.path.insert(0, str(ROOT / "scripts" / "router"))
import irt_fit  # noqa: E402

env_guard.enforce_torch_single_thread()

V1_DIR = ROOT / "data" / "gateway" / "v1"
OLD_IRT_PATH = ROOT / "data" / "router" / "irt_params.json"
OUT_DIR = ROOT / "data" / "router" / "v1"

WEAK_MODELS = [
    "qwen-flash",
    "gpt-5.6-luna",
    "gemini-3.1-flash-lite",
    "deepseek-v4-flash",
    "chat-claude-haiku-5-5",
]
STRONG_6_MODELS = [
    "chat-claude-sonnet-5-5",
    "chat-claude-opus-5-5",
    "chat-gpt-6.2-sol",
    "chat-gemini-4-neon",
    "chat-gemini-4-carbon",
    "chat-gemini-4-hydrogen",
    "chat-gpt-6.2-astra",  # 2026-12-08: Astra vào fit chính như model mạnh thứ 7 (có điền câu dễ như các model mạnh khác)
]
FIT_MODELS = sorted(WEAK_MODELS + STRONG_6_MODELS)
FIT_MODEL_SET = set(FIT_MODELS)
ASTRA_MODEL = "chat-gpt-6.2-astra"
GROUPS = ["Biến đổi", "Hành động", "Kiến thức", "Suy luận", "Sáng tạo", "Đọc"]


def calibration_bins(y: np.ndarray, q: np.ndarray, n_bins: int = 10) -> dict[str, Any]:
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    n_tot = len(y)
    for k in range(n_bins):
        lo, hi = float(edges[k]), float(edges[k + 1])
        mask = (q >= lo) & (q <= hi if k == n_bins - 1 else q < hi)
        cnt = int(mask.sum())
        label = f"[{lo:.1f}, {hi:.1f}{']' if k == n_bins - 1 else ')'}"
        if cnt == 0:
            bins.append({"bin": label, "n": 0, "p_pred": None, "p_obs": None, "gap": None})
            continue
        mp = float(q[mask].mean())
        mo = float(y[mask].mean())
        ece += (cnt / n_tot) * abs(mp - mo)
        bins.append({"bin": label, "n": cnt, "p_pred": mp, "p_obs": mo, "gap": mp - mo})
    brier = float(np.mean((q - y) ** 2))
    return {"ece": float(ece), "brier": brier, "bins": bins}


def load_v1_train_cells() -> dict[str, Any]:
    """Đọc data/gateway/v1 và chuẩn bị ô fit cho split='train'."""
    req_path = V1_DIR / "requests.jsonl"
    mat_path = V1_DIR / "matrix.jsonl"

    reqs = [json.loads(l) for l in req_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    raw_cells = [json.loads(l) for l in mat_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    req_by_id = {r["id"]: r for r in reqs}
    assert len(req_by_id) == len(reqs), "Trùng id trong requests.jsonl!"

    train_reqs = [r for r in reqs if r["split"] == "train"]
    test_reqs = [r for r in reqs if r["split"] == "test"]
    assert len(train_reqs) + len(test_reqs) == len(reqs), "Có split lạ ngoài train/test!"

    train_ids = sorted(r["id"] for r in train_reqs)
    test_ids = sorted(r["id"] for r in test_reqs)
    train_id_set = set(train_ids)
    test_id_set = set(test_ids)

    item_group = {r["id"]: r["provenance"]["irt_operation"] for r in reqs}
    item_subtype = {r["id"]: r["provenance"]["irt_subtype"] for r in reqs}

    cell_map: dict[tuple[str, str], dict[str, Any]] = {}
    for c in raw_cells:
        key = (c["item_id"], c["model"])
        assert key not in cell_map, f"Trùng ô {key} trong matrix.jsonl!"
        assert c["item_id"] in req_by_id, f"Ô không có câu hỏi: {key}"
        assert isinstance(c.get("pass"), bool), f"Trường pass không phải bool tại {key}: {c.get('pass')}"
        cell_map[key] = c

    # Ô thật trên train của 11 model chính (sắp thứ tự cố định)
    real_cells_train: list[tuple[str, str, str, int, int]] = []
    real_by_model_train: dict[str, list[int]] = defaultdict(list)
    for it in train_ids:
        grp = item_group[it]
        for m in FIT_MODELS:
            c = cell_map.get((it, m))
            if c is not None:
                y = 1 if c["pass"] is True else 0
                real_cells_train.append((it, grp, m, y, 1))
                real_by_model_train[m].append(y)

    # Câu dễ trên train: cả 5 model yếu đều có ô thật và pass=True
    easy_train_ids: list[str] = []
    for it in train_ids:
        if all(cell_map.get((it, wm), {}).get("pass") is True for wm in WEAK_MODELS):
            easy_train_ids.append(it)
    easy_train_set = set(easy_train_ids)

    # Kiểm chứng giả thuyết câu dễ trên các ô thật train mà 6 model mạnh thực sự làm
    easy_check_n = 0
    easy_check_pass = 0
    for it in easy_train_ids:
        for sm in STRONG_6_MODELS:
            c = cell_map.get((it, sm))
            if c is not None:
                easy_check_n += 1
                easy_check_pass += int(c["pass"] is True)

    # Điền pass=True (y=1) CHỈ trong bộ nhớ cho câu dễ ở train mà 6 model mạnh không có ô
    imputed_cells_train: list[tuple[str, str, str, int, int]] = []
    imputed_by_model: Counter = Counter()
    for it in easy_train_ids:
        grp = item_group[it]
        for sm in STRONG_6_MODELS:
            if (it, sm) not in cell_map:
                imputed_cells_train.append((it, grp, sm, 1, 1))
                imputed_by_model[sm] += 1

    all_fit_cells_train = sorted(real_cells_train + imputed_cells_train, key=lambda x: (x[0], x[2]))

    # Ô còn khuyết trên train (trong tổng 3560 × 11)
    fit_cell_keys = {(c[0], c[2]) for c in all_fit_cells_train}
    missing_train_after_impute = [
        (it, m) for it in train_ids for m in FIT_MODELS if (it, m) not in fit_cell_keys
    ]

    # Astra: chỉ lấy ô thật trên train (theo đúng yêu cầu Bước 2)
    astra_real_train: list[tuple[str, str, str, int, int]] = []
    for it in train_ids:
        c = cell_map.get((it, ASTRA_MODEL))
        if c is not None:
            astra_real_train.append((it, item_group[it], ASTRA_MODEL, int(c["pass"] is True), 1))

    # Thêm danh sách Astra kèm điền câu dễ CHỈ để đối chiếu phụ với lần fit cũ (không làm tham số chính)
    astra_imp_train = list(astra_real_train)
    n_astra_imp = 0
    for it in easy_train_ids:
        if (it, ASTRA_MODEL) not in cell_map:
            astra_imp_train.append((it, item_group[it], ASTRA_MODEL, 1, 1))
            n_astra_imp += 1

    # Thống kê số ô test (chỉ đếm để kiểm tra toàn vẹn, KHÔNG đưa vào fit/CV)
    n_test_cells_11 = sum(1 for it in test_ids for m in FIT_MODELS if (it, m) in cell_map)
    n_test_cells_astra = sum(1 for it in test_ids if (it, ASTRA_MODEL) in cell_map)

    return {
        "n_total_requests": len(reqs),
        "n_total_matrix_cells": len(raw_cells),
        "train_ids": train_ids,
        "n_train_items": len(train_ids),
        "n_test_items": len(test_ids),
        "n_test_cells_11": n_test_cells_11,
        "n_test_cells_astra": n_test_cells_astra,
        "item_group_train": {it: item_group[it] for it in train_id_set},
        "item_subtype_train": {it: item_subtype[it] for it in train_id_set},
        "easy_train_ids": easy_train_ids,
        "easy_hypothesis_check_train": {
            "n_real_strong6_on_easy_train": easy_check_n,
            "n_pass": easy_check_pass,
            "pass_rate": easy_check_pass / max(easy_check_n, 1),
        },
        "real_cells_train": real_cells_train,
        "imputed_cells_train": imputed_cells_train,
        "all_fit_cells_train": all_fit_cells_train,
        "imputed_by_model": dict(imputed_by_model),
        "real_by_model_train": {
            m: {"n": len(v), "pass": int(sum(v)), "pass_rate": float(np.mean(v))}
            for m, v in sorted(real_by_model_train.items())
        },
        "missing_train_after_impute": missing_train_after_impute,
        "astra_real_train": astra_real_train,
        "astra_with_imputed_train": astra_imp_train,
        "n_astra_imputed_diag": n_astra_imp,
    }


def build_imputed_from_observed_real(
    obs_real_cells: list[tuple[str, str, str, int, int]],
    item_group: dict[str, str],
) -> list[tuple[str, str, str, int, int]]:
    """Điền câu dễ CHỈ dựa trên các ô thật được phép quan sát trong fold train (chống rò tuyệt đối)."""
    obs_map = {(c[0], c[2]): c[3] for c in obs_real_cells}
    items = sorted({c[0] for c in obs_real_cells})
    imp: list[tuple[str, str, str, int, int]] = []
    for it in items:
        if all(obs_map.get((it, wm)) == 1 for wm in WEAK_MODELS):
            grp = item_group[it]
            for sm in STRONG_6_MODELS:
                if (it, sm) not in obs_map:
                    imp.append((it, grp, sm, 1, 1))
    return imp


def run_10fold_cv_real_cells(
    real_cells_train: list[tuple[str, str, str, int, int]],
    item_group_train: dict[str, str],
    item_subtype_train: dict[str, str],
    n_folds: int = 10,
    seed: int = 42,
) -> dict[str, Any]:
    """10-fold CV giấu 10% ô THẬT (không bao giờ chấm trên ô điền)."""
    rng = random.Random(seed)
    idx = list(range(len(real_cells_train)))
    rng.shuffle(idx)
    folds = [idx[k::n_folds] for k in range(n_folds)]

    modes = ["baseline", "fixed", "item", "subtype"]
    oof_y: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    oof_q: dict[str, list[np.ndarray]] = {m: [] for m in modes}
    fold_metrics: dict[str, list[dict[str, Any]]] = {m: [] for m in modes}

    for fi in range(n_folds):
        t0 = time.time()
        te_set = set(folds[fi])
        te_real = [real_cells_train[k] for k in folds[fi]]
        tr_real = [real_cells_train[k] for k in range(len(real_cells_train)) if k not in te_set]
        # Điền câu dễ nghiêm ngặt từ tr_real của fold này
        tr_imp = build_imputed_from_observed_real(tr_real, item_group_train)
        tr_fit = tr_real + tr_imp

        for m in modes:
            if m == "baseline":
                p = irt_fit.baseline_rates(tr_real, te_real)
            elif m == "fixed":
                f = irt_fit.fit_irt(tr_fit, a_mode="fixed", excluded_items=set())
                p = irt_fit.predict(f, te_real)
            elif m == "item":
                f = irt_fit.fit_irt(tr_fit, a_mode="item", excluded_items=set())
                p = irt_fit.predict(f, te_real)
            elif m == "subtype":
                f = irt_fit.fit_irt(tr_fit, a_mode="subtype", item_subtype=item_subtype_train, excluded_items=set())
                p = irt_fit.predict(f, te_real)
            else:
                raise ValueError(m)
            y, q = irt_fit.expand_trials(te_real, p)
            ll = irt_fit.log_loss(y, q)
            au = irt_fit.auc(y, q)
            br = float(np.mean((q - y) ** 2))
            fold_metrics[m].append({
                "fold": fi,
                "n_real_eval": int(len(y)),
                "n_train_real": len(tr_real),
                "n_train_imputed": len(tr_imp),
                "log_loss": ll,
                "auc": au,
                "brier": br,
            })
            oof_y[m].append(y)
            oof_q[m].append(q)

        dt = time.time() - t0
        print(
            f"  [CV fold {fi+1:2d}/{n_folds}] ({dt:.1f}s) "
            f"item: LL={fold_metrics['item'][-1]['log_loss']:.4f} AUC={fold_metrics['item'][-1]['auc']:.4f} | "
            f"subtype: LL={fold_metrics['subtype'][-1]['log_loss']:.4f} AUC={fold_metrics['subtype'][-1]['auc']:.4f}",
            flush=True,
        )

    summary: dict[str, Any] = {}
    for m in modes:
        y_all = np.concatenate(oof_y[m])
        q_all = np.concatenate(oof_q[m])
        lls = [r["log_loss"] for r in fold_metrics[m]]
        aucs = [r["auc"] for r in fold_metrics[m]]
        cal = calibration_bins(y_all, q_all, n_bins=10)
        summary[m] = {
            "n_real_cells_evaluated": int(len(y_all)),
            "cv10_pooled_log_loss": irt_fit.log_loss(y_all, q_all),
            "cv10_pooled_auc": irt_fit.auc(y_all, q_all),
            "cv10_mean_log_loss": float(np.mean(lls)),
            "cv10_sd_log_loss": float(np.std(lls, ddof=1)),
            "cv10_mean_auc": float(np.mean(aucs)),
            "cv10_sd_auc": float(np.std(aucs, ddof=1)),
            "cv10_calibration": cal,
            "folds": fold_metrics[m],
        }
    return summary


def run_bootstrap_v1(
    fit_cells: list[tuple[str, str, str, int, int]],
    a_mode: str,
    item_subtype: dict[str, str],
    B: int = 100,
    seed: int = 42,
):
    rng = random.Random(seed)
    by_item: dict[str, list[tuple[str, str, str, int, int]]] = defaultdict(list)
    for c in fit_cells:
        by_item[c[0]].append(c)
    ids = sorted(by_item.keys())
    draws = []
    for bi in range(B):
        sample = []
        sample_sub = {}
        for r, it in enumerate(rng.choices(ids, k=len(ids))):
            new_id = f"{it}#{r}"
            if a_mode == "subtype":
                sample_sub[new_id] = item_subtype[it]
            sample.extend((new_id,) + c[1:] for c in by_item[it])
        f = irt_fit.fit_irt(
            sample,
            a_mode=a_mode,
            item_subtype=sample_sub if a_mode == "subtype" else None,
            excluded_items=set(),
            max_iter=300,
        )
        draws.append((f.models, f.groups, f.theta_mg(), f.theta.copy()))
        if (bi + 1) % 20 == 0:
            print(f"  [bootstrap] {bi + 1}/{B}", flush=True)
    return draws


def summarize_bootstrap(fit: irt_fit.Fit, draws) -> dict[str, Any]:
    models, groups = fit.models, fit.groups
    M, G = len(models), len(groups)
    B = len(draws)
    arr = np.full((B, M, G), np.nan)
    arr_chung = np.full((B, M), np.nan)
    for bi, (dm, dg, dth, dchung) in enumerate(draws):
        mi = {m: k for k, m in enumerate(dm)}
        gi = {g: k for k, g in enumerate(dg)}
        for j, m in enumerate(models):
            if m in mi:
                arr_chung[bi, j] = dchung[mi[m]]
                for k, g in enumerate(groups):
                    if g in gi:
                        arr[bi, j, k] = dth[mi[m], gi[g]]
    overall = np.nanmean(arr, axis=2)  # TB 6 nhóm [B, M]
    res: dict[str, Any] = {}
    for j, m in enumerate(models):
        ov_d = overall[:, j]
        ch_d = arr_chung[:, j]
        res[m] = {
            "mean_6g": {
                "point": float(fit.theta_mg()[j].mean()),
                "boot_mean": float(np.nanmean(ov_d)),
                "se": float(np.nanstd(ov_d, ddof=1)),
                "ci95": [float(np.nanpercentile(ov_d, 2.5)), float(np.nanpercentile(ov_d, 97.5))],
            },
            "theta_chung": {
                "point": float(fit.theta[j]),
                "boot_mean": float(np.nanmean(ch_d)),
                "se": float(np.nanstd(ch_d, ddof=1)),
                "ci95": [float(np.nanpercentile(ch_d, 2.5)), float(np.nanpercentile(ch_d, 97.5))],
            },
            "groups": {},
        }
        for k, g in enumerate(groups):
            gd = arr[:, j, k]
            res[m]["groups"][g] = {
                "point": float(fit.theta_mg()[j, k]),
                "boot_mean": float(np.nanmean(gd)),
                "se": float(np.nanstd(gd, ddof=1)),
                "ci95": [float(np.nanpercentile(gd, 2.5)), float(np.nanpercentile(gd, 97.5))],
            }
    return res


def compare_with_old_irt(new_theta: dict[str, Any]) -> dict[str, Any]:
    old_p = json.loads(OLD_IRT_PATH.read_text(encoding="utf-8"))
    old_theta = old_p["theta"]
    comp: dict[str, Any] = {}
    for m in FIT_MODELS:
        if m not in old_theta:
            continue
        nt = new_theta[m]
        ot = old_theta[m]
        new_m6 = float(np.mean([nt[g] for g in GROUPS]))
        old_m6 = float(np.mean([ot[g] for g in GROUPS]))
        comp[m] = {
            "chung": {"old": float(ot["chung"]), "new": float(nt["chung"]), "diff": float(nt["chung"] - ot["chung"])},
            "mean_6g": {"old": old_m6, "new": new_m6, "diff": float(new_m6 - old_m6)},
            "groups": {
                g: {"old": float(ot[g]), "new": float(nt[g]), "diff": float(nt[g] - ot[g])}
                for g in GROUPS
            },
        }

    return comp


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--folds", type=int, default=10)
    ap.add_argument("--boot", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    t_start = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=== BƯỚC 1: Chuẩn bị ô fit từ data/gateway/v1 ===", flush=True)
    ds = load_v1_train_cells()
    n_real = len(ds["real_cells_train"])
    n_imp = len(ds["imputed_cells_train"])
    n_tot = len(ds["all_fit_cells_train"])
    print(f"  Tổng câu v1: {ds['n_total_requests']} (train={ds['n_train_items']}, test={ds['n_test_items']})", flush=True)
    print(f"  Câu dễ ở train (cả 5 model yếu đạt): {len(ds['easy_train_ids'])} / {ds['n_train_items']}", flush=True)
    print(f"  Kiểm giả thuyết câu dễ trên ô thật train của 6 model mạnh: "
          f"{ds['easy_hypothesis_check_train']['n_pass']}/{ds['easy_hypothesis_check_train']['n_real_strong6_on_easy_train']} "
          f"({ds['easy_hypothesis_check_train']['pass_rate']*100:.2f}%)", flush=True)
    print(f"  Ô fit 12 model trên train: {n_tot} = {n_real} ô thật + {n_imp} ô điền "
          f"(khuyết {len(ds['missing_train_after_impute'])} ô trên {ds['n_train_items']*12})", flush=True)
    print(f"  Ô thật train của Astra: {len(ds['astra_real_train'])}", flush=True)

    print(f"\n=== BƯỚC 2a: {args.folds}-fold CV giấu 10% ô THẬT (seed={args.seed}) ===", flush=True)
    cv = run_10fold_cv_real_cells(
        ds["real_cells_train"],
        ds["item_group_train"],
        ds["item_subtype_train"],
        n_folds=args.folds,
        seed=args.seed,
    )
    for m in ("baseline", "fixed", "item", "subtype"):
        s = cv[m]
        print(
            f"  {m:8s} | n_real={s['n_real_cells_evaluated']} | "
            f"LL={s['cv10_pooled_log_loss']:.5f} | AUC={s['cv10_pooled_auc']:.5f} | "
            f"ECE={s['cv10_calibration']['ece']:.5f} | Brier={s['cv10_calibration']['brier']:.5f}",
            flush=True,
        )

    ll_item = cv["item"]["cv10_pooled_log_loss"]
    ll_sub = cv["subtype"]["cv10_pooled_log_loss"]
    best_mode = "item" if ll_item <= ll_sub else "subtype"
    print(f"\n>>> Chọn a_mode = {best_mode!r} (item LL={ll_item:.5f} vs subtype LL={ll_sub:.5f})", flush=True)

    print(f"\n=== BƯỚC 2b: Fit chính 12 model trên train (a_mode={best_mode}) ===", flush=True)
    t0 = time.time()
    fit = irt_fit.fit_irt(
        ds["all_fit_cells_train"],
        a_mode=best_mode,
        item_subtype=ds["item_subtype_train"] if best_mode == "subtype" else None,
        excluded_items=set(),
    )
    assert fit.groups == GROUPS, f"Thứ tự nhóm khác chuẩn: {fit.groups}"
    assert fit.models == FIT_MODELS, f"Thứ tự model khác chuẩn: {fit.models}"
    print(f"  Fit xong trong {time.time()-t0:.2f}s | objective={fit.extra['objective']:.2f} | n_a={fit.extra['n_a_params']}", flush=True)

    alt_mode = "subtype" if best_mode == "item" else "item"
    fit_alt = irt_fit.fit_irt(
        ds["all_fit_cells_train"],
        a_mode=alt_mode,
        item_subtype=ds["item_subtype_train"] if alt_mode == "subtype" else None,
        excluded_items=set(),
    )

    print(f"\n=== BƯỚC 2d: Bootstrap B={args.boot} theo câu (seed={args.seed}) ===", flush=True)
    t0 = time.time()
    draws = run_bootstrap_v1(
        ds["all_fit_cells_train"],
        a_mode=best_mode,
        item_subtype=ds["item_subtype_train"],
        B=args.boot,
        seed=args.seed,
    )
    boot_sum = summarize_bootstrap(fit, draws)
    print(f"  Bootstrap xong trong {time.time()-t0:.1f}s", flush=True)

    params = fit.to_json()
    params["dataset"] = "data/gateway/v1"
    params["splits_used"] = ["train"]
    params["n_items"] = len(fit.items)
    params["n_cells"] = n_tot
    params["n_real_cells"] = n_real
    params["n_imputed_cells"] = n_imp
    params["seed"] = args.seed
    params["cv_selected_reason"] = (
        f"10-fold CV trên {cv['item']['n_real_cells_evaluated']} ô thật train: "
        f"item LL={ll_item:.5f} (AUC={cv['item']['cv10_pooled_auc']:.5f}) "
        f"vs subtype LL={ll_sub:.5f} (AUC={cv['subtype']['cv10_pooled_auc']:.5f})"
    )
    params["bootstrap_se"] = {
        m: {
            "mean_6g_se": boot_sum[m]["mean_6g"]["se"],
            "theta_chung_se": boot_sum[m]["theta_chung"]["se"],
            **{g: boot_sum[m]["groups"][g]["se"] for g in fit.groups},
        }
        for m in fit.models
    }

    params_path = OUT_DIR / "irt_params.json"
    params_path.write_text(json.dumps(params, ensure_ascii=False, indent=1), encoding="utf-8")

    comp_old = compare_with_old_irt(params["theta"])
    theta_corr = float(np.corrcoef(fit.theta_mg().ravel(), fit_alt.theta_mg().ravel())[0, 1])
    b_corr = float(np.corrcoef(fit.b, fit_alt.b)[0, 1])

    def _stats(arr: np.ndarray) -> dict[str, float]:
        return {
            "n": int(len(arr)),
            "mean": float(np.mean(arr)),
            "sd": float(np.std(arr, ddof=1)),
            "min": float(np.min(arr)),
            "p10": float(np.percentile(arr, 10)),
            "median": float(np.median(arr)),
            "p90": float(np.percentile(arr, 90)),
            "max": float(np.max(arr)),
        }

    analysis = {
        "meta": {
            "dataset": "data/gateway/v1",
            "seed": args.seed,
            "n_folds": args.folds,
            "n_boot": args.boot,
            "best_mode": best_mode,
            "alt_mode": alt_mode,
            "torch_threads": int(torch.get_num_threads()),
            "elapsed_s": round(time.time() - t_start, 2),
            "n_total_requests": ds["n_total_requests"],
            "n_total_matrix_cells": ds["n_total_matrix_cells"],
            "n_train_items": ds["n_train_items"],
            "n_test_items_held_out": ds["n_test_items"],
            "n_test_cells_11_held_out": ds["n_test_cells_11"],
            "n_test_cells_astra_held_out": ds["n_test_cells_astra"],
            "n_easy_train_items": len(ds["easy_train_ids"]),
            "easy_hypothesis_check_train": ds["easy_hypothesis_check_train"],
            "n_real_cells_train_11": n_real,
            "n_imputed_cells_train_6strong": n_imp,
            "n_total_fit_cells_train_11": n_tot,
            "imputed_by_model": ds["imputed_by_model"],
            "real_by_model_train": ds["real_by_model_train"],
            "missing_train_after_impute": ds["missing_train_after_impute"],
            "theta_corr_item_vs_subtype": theta_corr,
            "b_corr_item_vs_subtype": b_corr,
        },
        "cv_10fold_real_cells": cv,
        "groups": fit.groups,
        "models": fit.models,
        "theta": params["theta"],
        "a_by_subtype": fit.extra.get("a_by_subtype") or fit_alt.extra.get("a_by_subtype"),
        "bootstrap": boot_sum,
        "item_param_summary": {
            "a_all": _stats(fit.a),
            "b_all": _stats(fit.b),
        },
        "comparison_vs_old_irt": comp_old,
    }
    ana_path = OUT_DIR / "irt_fit_analysis.json"
    ana_path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nĐã lưu {params_path} và {ana_path} (tổng thời gian {time.time()-t_start:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
