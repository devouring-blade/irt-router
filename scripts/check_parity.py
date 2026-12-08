"""Kiểm parity: P của runtime mới trên 305 câu test phải trùng P đã lưu khi thi (data/benchmark/test_P_12.npz).

Chạy: python scripts/check_parity.py [--n 50]
In sai số tuyệt đối lớn nhất và p50/p95 độ trễ bộ đoán.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from irt_router import paths  # noqa: E402
from irt_router.predictor.runtime import PredictorRuntime  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="số câu test kiểm (0 = tất cả 305)")
    ap.add_argument("--backend", default="torch")
    args = ap.parse_args()

    saved = np.load(paths.BENCHMARK / "test_P_12.npz")
    ids = [str(x) for x in saved["item_ids"]]
    models = [str(x) for x in saved["models"]]
    P_ref = saved["P"].astype(np.float64)
    reqs = {}
    with (paths.BENCHMARK / "requests.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in set(ids):
                reqs[r["id"]] = r
    if args.n:
        ids = ids[: args.n]

    rt = PredictorRuntime(backend=args.backend)
    print(f"nạp {rt.load_time_s:.1f}s, backend={args.backend}, sổ {rt.registry_version}, {len(rt.order_cheap)} model")
    for i in ids[:3]:
        rt.predict(reqs[i])
    lats, max_abs = [], 0.0
    for k, it in enumerate(ids):
        t0 = time.perf_counter()
        out = rt.predict(reqs[it])
        lats.append((time.perf_counter() - t0) * 1000)
        row = P_ref[k]
        for j, m in enumerate(models):
            max_abs = max(max_abs, abs(out["P"][m] - row[j]))
    lats = np.array(lats)
    print(f"{len(ids)} câu: sai số |ΔP| lớn nhất = {max_abs:.2e}; p50 = {np.percentile(lats, 50):.1f} ms, "
          f"p95 = {np.percentile(lats, 95):.1f} ms, trung bình = {lats.mean():.1f} ms")
    ok = max_abs < 1e-4
    print("PARITY OK" if ok else "PARITY FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
