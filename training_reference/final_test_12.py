"""Train bộ đoán cuối trên toàn bộ 3.560 câu train (cấu hình đã chốt, IRT 12 model có điền),
rồi đánh giá MỘT LẦN trên 305 câu test (12 model đều có ô thật). Bảng cùng dạng bảng train.
Chạy: .venv/Scripts/python.exe scripts/router/v1/final_test_12.py
"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402

from report_router_vs_single import ROOT, table  # noqa: E402
from step3_experiments import MODELS_11 as MODELS  # noqa: E402  (12 model)
from step3_export_model import FINAL_DIR, train_and_export_config  # noqa: E402
from step5_6_eval_test import predict_batch_from_exported  # noqa: E402

D = ROOT / "data/router/v1"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    assert len(MODELS) == 12
    chosen = json.loads((D / "predictor_chosen.json").read_text(encoding="utf-8"))["chosen_config"]
    print(f"Train bản cuối {chosen} trên toàn bộ train ...", flush=True)
    train_and_export_config(chosen, out_dir=FINAL_DIR)

    reqs = [json.loads(l) for l in open(ROOT / "data/gateway/v1/requests.jsonl", encoding="utf-8")]
    test_ids = sorted(r["id"] for r in reqs if r["split"] == "test")
    assert len(test_ids) == 305
    pred = predict_batch_from_exported(FINAL_DIR, test_ids)

    order = json.loads((D / "cost_latency_table.json").read_text(encoding="utf-8"))["order_cheap_to_expensive_12"]
    ccl = np.load(D / "cell_cost_latency.npz")
    all_ids = json.loads((D / "ids.json").read_text(encoding="utf-8"))
    pos = {it: i for i, it in enumerate(all_ids)}
    rows = np.array([pos[i] for i in test_ids])
    cm = [str(x) for x in ccl["models"]]
    cols = [cm.index(m) for m in order]
    real = ccl["has_real_cell"][rows][:, cols].astype(bool)
    assert real.all(), "test thiếu ô thật"
    P = pred["P"][:, [MODELS.index(m) for m in order]].astype(np.float64)
    Y = ccl["pass_mat"][rows][:, cols].astype(bool)
    C = ccl["cost_usd_mat"][rows][:, cols].astype(np.float64)
    assert not np.isnan(P).any() and not np.isnan(C).any()

    yv = Y.astype(np.float64).ravel()
    q = np.clip(P.ravel(), 1e-6, 1 - 1e-6)
    ll = float(-np.mean(yv * np.log(q) + (1 - yv) * np.log(1 - q)))
    note = (f"Test {len(test_ids)} câu, cả 12 model đều trả lời thật (3.660 ô). Bộ đoán train trên toàn bộ 3.560 câu train, "
            f"chưa từng thấy câu test. Log-loss của bộ đoán trên 3.660 ô test: {ll:.4f}. Tiền = chi phí quy đổi thật của các ô.")
    md = table(P, Y, C, order, "Test: router so với dùng một model", note)
    (ROOT / "reports/router/v1_retrain/BANG_TEST_12.md").write_text(md, encoding="utf-8")
    np.savez_compressed(D / "final" / "test_P_12.npz", item_ids=np.asarray(test_ids), P=pred["P"].astype(np.float32),
                        models=np.asarray(MODELS))
    print(md)


if __name__ == "__main__":
    main()
