"""Chạy 1 lần (người dùng duyệt 2026-12-08): v1_retrain và v2 trên 305 câu test, bản gốc + bản viết lại. Chỉ đoán nhóm/b/a. Bản CÓ metadata (đưa cả bản ghi, meta.use_case/domain)."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import json, gc, sys
from pathlib import Path
from irt_router.predictor.runtime import PredictorRuntime
RB = Path(r"E:\Work_Space\router-benchmark")
OUT = Path(__file__).with_name("test305_v1_vs_v2_co_meta.jsonl")
orig = [json.loads(l) for l in (RB / "data/gateway/v1/requests.jsonl").open(encoding="utf-8")]
orig = [r for r in orig if r.get("split") == "test"]
lab = {r["id"]: r["provenance"]["irt_operation"] for r in orig}
rw = [json.loads(l) for l in (RB / "data/router/v2_rewrite/requests_rewritten.jsonl").open(encoding="utf-8")]
rw = [r for r in rw if r["id"] in lab]
sets = {"goc": orig, "viet_lai": rw}
models = {"v1_retrain": Path(r"E:\Work_Space\irt-router\artifacts\predictor\v1_retrain"),
          "v2": Path(r"E:\Work_Space\irt-router\artifacts\predictor\v2")}
with OUT.open("w", encoding="utf-8") as fp:
    for mname, mdir in models.items():
        rt = PredictorRuntime(mdir)
        for sname, rows in sets.items():
            for r in rows:
                ip = rt.item_params(r)
                pg = {g: float(p) for g, p in zip(rt.groups, ip["p_group"])}
                fp.write(json.dumps({"model": mname, "set": sname, "id": r["id"], "true": lab[r["id"]],
                                     "pred": max(pg, key=pg.get), "p_group": pg, "b": ip["b"], "a": ip["a"]},
                                    ensure_ascii=False) + "\n")
            print(mname, sname, "xong", flush=True)
        del rt; gc.collect()
