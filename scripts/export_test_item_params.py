"""Lưu (p_group, a, b) của bộ đoán trên 305 câu test vào data/benchmark/test_item_params.npz,
để regression gate tính P của một model MỚI trên test mà không cần nạp encoder lại.
Chạy một lần: python scripts/export_test_item_params.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from irt_router import paths  # noqa: E402
from irt_router.predictor.runtime import PredictorRuntime  # noqa: E402


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    saved = np.load(paths.BENCHMARK / "test_P_12.npz")
    ids = [str(x) for x in saved["item_ids"]]
    reqs = {}
    with (paths.BENCHMARK / "requests.jsonl").open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["id"] in set(ids):
                reqs[r["id"]] = r
    rt = PredictorRuntime()
    pg, a, b = [], [], []
    for it in ids:
        ip = rt.item_params(reqs[it])
        pg.append(ip["p_group"])
        a.append(ip["a"])
        b.append(ip["b"])
    np.savez_compressed(paths.BENCHMARK / "test_item_params.npz", item_ids=np.array(ids), groups=np.array(rt.groups),
                        p_group=np.array(pg, dtype=np.float64), a=np.array(a), b=np.array(b))
    print(f"Đã ghi {paths.BENCHMARK / 'test_item_params.npz'} ({len(ids)} câu)")


if __name__ == "__main__":
    main()
