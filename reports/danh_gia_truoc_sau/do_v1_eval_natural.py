"""Đo bộ đoán v1_retrain (mốc TRƯỚC) trên tập đánh giá câu tự nhiên 480 câu.
Chạy: OMP_NUM_THREADS=1 HF_HOME=E:\Work_Space\_hf PYTHONPATH=E:\Work_Space\irt-router\src python do_v1_eval_natural.py
"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import json, collections, sys
from pathlib import Path
from irt_router.predictor.runtime import PredictorRuntime
SRC = Path(r"E:\Work_Space\router-benchmark\data\router\eval_natural\requests_natural.jsonl")
OUT = Path(__file__).with_name("v1_retrain_eval_natural.jsonl")
rt = PredictorRuntime()
rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
with OUT.open("w", encoding="utf-8") as fp:
    for r in rows:
        o = rt.predict(r["request"])
        fp.write(json.dumps({"id": r["id"], "true": r["label"]["operation"], "pred": o["predicted_group"],
                             "p_group": o["p_group"], "b": o["b"], "a": o["a"], "label": r["label"]}, ensure_ascii=False) + "\n")
print("xong", len(rows))
