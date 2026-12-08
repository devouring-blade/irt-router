"""Đo một bộ đoán trên bộ phụ (mặc định: v1_retrain trên requests_natural_v2.jsonl).
Chạy: python do_eval_bophu.py <đường_dẫn_bộ_phụ.jsonl> <file_ra.jsonl> [thư_mục_model]
"""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import json, sys
from pathlib import Path
from irt_router.predictor.runtime import PredictorRuntime
SRC, OUT = Path(sys.argv[1]), Path(sys.argv[2])
rt = PredictorRuntime(sys.argv[3]) if len(sys.argv) > 3 else PredictorRuntime()
rows = [json.loads(l) for l in SRC.open(encoding="utf-8")]
with OUT.open("w", encoding="utf-8") as fp:
    for r in rows:
        o = rt.predict(r["request"])
        fp.write(json.dumps({"id": r["id"], "true": r["label"]["operation"], "pred": o["predicted_group"],
                             "p_group": o["p_group"], "b": o["b"], "a": o["a"], "label": r["label"]}, ensure_ascii=False) + "\n")
print("xong", len(rows))
