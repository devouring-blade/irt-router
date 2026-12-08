"""Số liệu cho báo cáo test 12 model (không gọi API, chỉ ô thật trên 305 câu test).
Ghi reports/router/v1_retrain/test_analysis_12.json để dựng file Word.
Chạy: .venv/Scripts/python.exe scripts/router/v1/test_analysis_12.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)
import numpy as np  # noqa: E402

from report_router_vs_single import REF, ROOT, SHORT, TAUS  # noqa: E402
from step3_experiments import GROUPS, MODELS_11 as MODELS  # noqa: E402
from step3_export_model import FINAL_DIR  # noqa: E402
from step5_6_eval_test import predict_batch_from_exported  # noqa: E402

D = ROOT / "data/router/v1"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    req = {r["id"]: r for r in map(json.loads, open(ROOT / "data/gateway/v1/requests.jsonl", encoding="utf-8"))}
    test_ids = sorted(i for i, r in req.items() if r["split"] == "test")
    pred = predict_batch_from_exported(FINAL_DIR, test_ids)
    saved = np.load(D / "final/test_P_12.npz")
    assert np.allclose(saved["P"], pred["P"], atol=1e-5), "P khác lần chạy test"

    order = json.loads((D / "cost_latency_table.json").read_text(encoding="utf-8"))["order_cheap_to_expensive_12"]
    ccl = np.load(D / "cell_cost_latency.npz")
    pos = {it: i for i, it in enumerate(json.loads((D / "ids.json").read_text(encoding="utf-8")))}
    rows = np.array([pos[i] for i in test_ids])
    cm = [str(x) for x in ccl["models"]]
    cols = [cm.index(m) for m in order]
    P = pred["P"][:, [MODELS.index(m) for m in order]].astype(float)
    Y = ccl["pass_mat"][rows][:, cols].astype(bool)
    C = ccl["cost_usd_mat"][rows][:, cols].astype(float)
    n = len(test_ids)
    names = [SHORT[m] for m in order]
    ref_cost = C[:, order.index(REF)].sum()
    idx = np.arange(n)

    singles = [{"name": names[j], "ok": int(Y[:, j].sum()), "cost": float(C[:, j].sum())} for j in range(12)]
    routers, errors = [], []
    fb = P.argmax(1)
    for t in TAUS:
        ge = P >= t
        has = ge.any(1)
        ch = np.where(has, ge.argmax(1), fb)
        cnt = Counter(ch.tolist())
        use = [{"name": names[j], "n": c} for j, c in sorted(cnt.items(), key=lambda x: -x[1])]
        ok = Y[idx, ch]
        routers.append({"tau": t, "ok": int(ok.sum()), "cost": float(C[idx, ch].sum()), "use": use})
        errs = []
        for i in np.where(~ok)[0]:
            j = int(ch[i])
            right = np.where(Y[i])[0]
            if len(right) == 0:
                cause = "Không model nào làm đúng"
            elif not has[i]:
                cause = "Không model nào đạt τ, model P cao nhất lại sai"
            else:
                cause = "Bộ đoán tự tin sai (model được chọn có P ≥ τ nhưng làm sai)"
            r = req[test_ids[i]]
            skipped = [f"{names[k]} {P[i, k]:.2f}" for k in range(j)] if has[i] else []
            best = int(right[0]) if len(right) else None
            errs.append({
                "id": test_ids[i], "group": r["provenance"]["irt_operation"],
                "domain": r["meta"].get("domain"), "lang": r["meta"]["language"],
                "chosen": names[j], "p_chosen": round(float(P[i, j]), 3),
                "skipped": skipped,
                "cheapest_right": names[best] if best is not None else None,
                "p_cheapest_right": round(float(P[i, best]), 3) if best is not None else None,
                "n_right": int(len(right)),
                "pred_group": GROUPS[int(pred["p_group"][i].argmax())],
                "pred_b": round(float(pred["b"][i]), 2),
                "cause": cause,
            })
        errors.append({"tau": t, "items": errs, "causes": dict(Counter(e["cause"] for e in errs))})

    # So sánh: với mỗi mức độ đúng của model đơn lẻ, model rẻ nhất đạt và mức router rẻ nhất đạt
    comp = []
    for target in sorted({s["ok"] for s in singles}):
        cand_s = [s for s in singles if s["ok"] >= target]
        s_best = min(cand_s, key=lambda s: s["cost"])
        cand_r = [r for r in routers if r["ok"] >= target]
        r_best = min(cand_r, key=lambda r: r["cost"]) if cand_r else None
        comp.append({"target": target, "single": s_best, "router": r_best})
    out = {"n": n, "ref_cost": float(ref_cost), "singles": singles, "routers": routers,
           "oracle": {"ok": int(Y.any(1).sum()), "cost": float(C[idx, np.where(Y.any(1), Y.argmax(1), 0)].sum())},
           "comparison": comp, "errors": errors}
    p = ROOT / "reports/router/v1_retrain/test_analysis_12.json"
    p.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for e in errors:
        print(e["tau"], len(e["items"]), e["causes"])
    for c in comp:
        r = c["router"]
        print(c["target"], c["single"]["name"], round(c["single"]["cost"], 4), r and (r["tau"], r["ok"], round(r["cost"], 4)))


if __name__ == "__main__":
    main()
