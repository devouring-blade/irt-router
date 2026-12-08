"""Kiểm parity bộ đoán v2 KHÔNG dùng câu test: 200 câu train gốc (seed 42).

So đầu ra runtime (tính lại embedding + đặc trưng từ request) với đầu ra của chính gói v2 trên
đặc trưng + embedding đã lưu lúc train (router-benchmark: data/router/v2/features_v2.parquet,
data/router/v1/emb/A2_e5_small.npy). Lệch p_group > 1e-4 là lỗi.
Chạy: python scripts/check_parity_v2.py [--n 200] [--rb E:/Work_Space/router-benchmark]
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from irt_router import paths  # noqa: E402
from irt_router.features.request import transform_feature_matrix  # noqa: E402
from irt_router.predictor.runtime import PredictorRuntime  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--rb", default=r"E:\Work_Space\router-benchmark")
    args = ap.parse_args()
    rb = Path(args.rb)
    import pandas as pd

    feats = pd.read_parquet(rb / "data/router/v2/features_v2.parquet")
    feats = feats[feats["is_rewritten"] == 0].set_index("id")
    ids_v1 = json.loads((rb / "data/router/v1/ids.json").read_text(encoding="utf-8"))
    if isinstance(ids_v1, dict):
        ids_v1 = ids_v1.get("ids") or ids_v1.get("all") or next(v for v in ids_v1.values() if isinstance(v, list))
    emb = np.load(rb / "data/router/v1/emb/A2_e5_small.npy", mmap_mode="r")
    assert emb.shape[0] == len(ids_v1), (emb.shape, len(ids_v1))
    row_of = {i: k for k, i in enumerate(ids_v1)}

    recs = [json.loads(l) for l in (paths.BENCHMARK / "requests.jsonl").open(encoding="utf-8")]
    train = [r for r in recs if r["split"] == "train" and r["id"] in feats.index]
    random.Random(42).shuffle(train)
    train = train[: args.n]

    rt = PredictorRuntime()
    print(f"Gói: {rt.dir} ({rt.cfg['version']}, {rt.cfg['exp_name']})")
    cols = rt.base_cols
    d_pg, d_b, d_la, agree = [], [], [], 0
    for r in train:
        ip = rt.item_params(r)  # cả bản ghi: metadata nằm ở r["meta"]
        raw = feats.loc[[r["id"]], cols].to_numpy(dtype=np.float64)
        x = np.hstack([rt.bundle["pca"].transform(np.asarray(emb[row_of[r["id"]]])[None, :]),
                       transform_feature_matrix(raw, cols)]).astype(np.float32)
        pg = rt.bundle["clf_g"].predict_proba(x)[0]
        b = float(rt.bundle["reg_b"].predict(x)[0])
        la = float(np.clip(rt.bundle["reg_a"].predict(x)[0], -2.5, 2.5))
        d_pg.append(float(np.abs(pg - ip["p_group"]).max()))
        d_b.append(abs(b - ip["b"]))
        d_la.append(abs(la - ip["log_a"]))
        agree += int(np.argmax(pg) == np.argmax(ip["p_group"]))
    out = {"n": len(train), "max_abs_p_group": max(d_pg), "p95_abs_p_group": float(np.percentile(d_pg, 95)),
           "max_abs_b": max(d_b), "max_abs_log_a": max(d_la), "same_group": agree}
    print(json.dumps(out, ensure_ascii=False, indent=1))
    worst = sorted(zip(d_pg, [r["id"] for r in train]), reverse=True)[:5]
    print("Lệch p_group lớn nhất:", [(i, round(v, 6)) for v, i in worst])
    if out["max_abs_p_group"] > 1e-4:
        print("CẢNH BÁO: lệch p_group > 1e-4")
        sys.exit(1)


if __name__ == "__main__":
    main()
