"""Bước 3 (Chuẩn bị nền): Chia 5-fold theo group_id trên train, fit IRT chống rò từng fold, và trích xuất đặc trưng số (31 v1 + C1..C4).

Quy tắc:
  - Chỉ đọc requests.jsonl để trích đặc trưng request (không đọc eval/provenance ngoài group_id & irt_operation của train để chia fold).
  - Tuyệt đối không đụng ô test của matrix.jsonl.
  - 5-fold StratifiedGroupKFold theo provenance.group_id, cân theo provenance.irt_operation, seed=42, CHỈ trên 3.560 câu train.
  - Mỗi fold k=0..4: fit IRT (a_mode từ irt_params.json) chỉ trên 4 fold ngoài (điền câu dễ chỉ từ ô thật của 4 fold ngoài) -> data/router/v1/irt_folds/fold_k.json.
  - Lưu:
      data/router/v1/ids.json
      data/router/v1/folds.json
      data/router/v1/irt_folds/fold_0..4.json
      data/router/v1/features_v1.parquet
"""
from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from sklearn.model_selection import StratifiedGroupKFold  # noqa: E402
from transformers import AutoTokenizer  # noqa: E402

env_guard.enforce_torch_single_thread()

sys.path.insert(0, str(ROOT / "scripts" / "router"))
import irt_fit  # noqa: E402
from request_utils import (  # noqa: E402
    C1_COLS,
    C2_COLS,
    C3_COLS,
    C4_COLS,
    V1_31_COLS,
    extract_all_features_from_parsed,
    format_request_text,
    parse_request_parts,
)
from step1_2_irt import (  # noqa: E402
    FIT_MODELS,
    GROUPS,
    build_imputed_from_observed_real,
    load_v1_train_cells,
)

env_guard.enforce_torch_single_thread()

V1_DIR = ROOT / "data" / "gateway" / "v1"
OUT_DIR = ROOT / "data" / "router" / "v1"
IRT_FOLDS_DIR = OUT_DIR / "irt_folds"
TOKENIZER_NAME = "intfloat/multilingual-e5-base"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    IRT_FOLDS_DIR.mkdir(parents=True, exist_ok=True)

    reqs = [json.loads(l) for l in (V1_DIR / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    all_ids = [r["id"] for r in reqs]
    assert len(all_ids) == 3865 and len(set(all_ids)) == 3865
    (OUT_DIR / "ids.json").write_text(json.dumps(all_ids, ensure_ascii=False, indent=1), encoding="utf-8")

    # 1. Chia 5-fold theo provenance.group_id CHỈ trên train (seed=42)
    train_reqs = sorted([r for r in reqs if r["split"] == "train"], key=lambda r: r["id"])
    assert len(train_reqs) == 3560
    train_ids = [r["id"] for r in train_reqs]
    group_to_idx = {g: j for j, g in enumerate(GROUPS)}
    y_op = np.array([group_to_idx[r["provenance"]["irt_operation"]] for r in train_reqs], dtype=np.int64)
    gids = np.array([str(r["provenance"]["group_id"]) for r in train_reqs], dtype=object)

    # 2026-12-08 (người dùng chốt): chỉ chia 5 bộ trên X (câu đủ 12 ô thật) theo data/router/v1/folds_x.json.
    #   fold = k  : câu X của bộ k, và câu Y cùng group_id với bộ k (giữ ngoài train lượt k để chống rò; KHÔNG dùng chấm)
    #   fold = -1 : câu Y còn lại, luôn nằm trong phần train ở cả 5 lượt
    fx = json.loads((OUT_DIR / "folds_x.json").read_text(encoding="utf-8"))
    fold_of = {it: int(k) for it, k in fx["fold_of_x"].items()}
    for rd in fx["rounds"]:
        for it in rd["y_excluded"]:
            assert it not in fold_of
            fold_of[it] = int(rd["fold"])
    fold_arr = np.array([fold_of.get(it, -1) for it in train_ids], dtype=np.int64)
    del y_op

    # Kiểm chứng 0 rò group_id: mỗi group_id có câu bị giữ ngoài ở lượt k thì không có câu nào ở phần train lượt k
    for k in range(5):
        held = {g for g, fk in zip(gids.tolist(), fold_arr.tolist()) if fk == k}
        trained = {g for g, fk in zip(gids.tolist(), fold_arr.tolist()) if fk != k}
        assert not (held & trained), f"Rò group_id ở lượt {k}: {list(held & trained)[:5]}"

    folds_dict = {it: int(fk) for it, fk in zip(train_ids, fold_arr.tolist())}
    (OUT_DIR / "folds.json").write_text(json.dumps(folds_dict, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"[step3_prepare] Đã chia 5-fold cho {len(train_ids)} câu train (0 group_id rò): "
          f"{ {k: int((fold_arr == k).sum()) for k in range(5)} }", flush=True)

    # 2. Fit IRT chống rò cho từng fold k=0..4
    irt_full = json.loads((OUT_DIR / "irt_params.json").read_text(encoding="utf-8"))
    a_mode = irt_full["a_mode"]
    ds = load_v1_train_cells()
    real_cells = ds["real_cells_train"]
    item_grp = ds["item_group_train"]
    item_sub = ds["item_subtype_train"]

    for k in range(5):
        tf0 = time.time()
        holdout_ids = {it for it, fk in folds_dict.items() if fk == k}
        tr_real = [c for c in real_cells if c[0] not in holdout_ids]
        tr_imp = build_imputed_from_observed_real(tr_real, item_grp)
        tr_cells = tr_real + tr_imp
        fk_fit = irt_fit.fit_irt(
            tr_cells,
            a_mode=a_mode,
            item_subtype=item_sub if a_mode == "subtype" else None,
            excluded_items=set(),
        )
        obj = fk_fit.to_json()
        for it_id, info in obj["items"].items():
            info["log_a"] = float(np.log(max(float(info["a"]), 1e-12)))
        obj["fold"] = k
        obj["n_train_items"] = len(fk_fit.items)
        obj["n_holdout_items"] = len(holdout_ids)
        obj["n_train_real_cells"] = len(tr_real)
        obj["n_train_imputed_cells"] = len(tr_imp)
        (IRT_FOLDS_DIR / f"fold_{k}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"  [irt_fold {k}] {len(fk_fit.items)} câu ({len(tr_real)} thật + {len(tr_imp)} điền) trong {time.time()-tf0:.2f}s", flush=True)

    # 3. Trích xuất 31 đặc trưng v1 + C1 + C2 + C3 + C4 cho 3.865 câu
    print(f"[step3_prepare] Nạp tokenizer {TOKENIZER_NAME} (XLM-R 250k vocab) để đếm token...", flush=True)
    tok = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tok.model_max_length = 10**9

    parsed_list = [parse_request_parts(r) for r in reqs]
    req_texts = [
        format_request_text(p["full_question"], p["tools"], p["choices"], prefix="query: ")
        for p in parsed_list
    ]
    q_texts = [p["full_question"] for p in parsed_list]

    n_tok_full: list[int] = []
    n_tok_q: list[int] = []
    bs = 256
    for i in range(0, len(reqs), bs):
        ef = tok(req_texts[i : i + bs], truncation=False, padding=False, add_special_tokens=True)
        eq = tok(q_texts[i : i + bs], truncation=False, padding=False, add_special_tokens=True)
        n_tok_full.extend(len(x) for x in ef["input_ids"])
        n_tok_q.extend(len(x) for x in eq["input_ids"])

    feat_rows: list[dict[str, Any]] = []
    expected_cols = V1_31_COLS + C1_COLS + C2_COLS + C3_COLS + C4_COLS
    for i, r in enumerate(reqs):
        fdict = extract_all_features_from_parsed(parsed_list[i], n_tok_full[i], n_tok_q[i])
        row_out: dict[str, Any] = {"id": r["id"]}
        for c in expected_cols:
            row_out[c] = float(fdict[c])
        feat_rows.append(row_out)

    df = pd.DataFrame(feat_rows)
    assert len(df) == 3865
    for c in expected_cols:
        arr = df[c].to_numpy(dtype=np.float64)
        assert not np.isnan(arr).any() and not np.isinf(arr).any(), f"NaN/Inf ở cột {c}"

    pq_path = OUT_DIR / "features_v1.parquet"
    df.to_parquet(pq_path, index=False)
    print(
        f"[step3_prepare] Đã lưu {pq_path} ({len(df)} dòng, {len(expected_cols)} đặc trưng: "
        f"31 v1 + {len(C1_COLS)} C1 + {len(C2_COLS)} C2 + {len(C3_COLS)} C3 + {len(C4_COLS)} C4) "
        f"trong {time.time()-t0:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
