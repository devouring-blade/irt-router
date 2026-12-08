"""Đường Pareto chi phí × chất lượng (× độ trễ) trên 305 câu test: 12 model đơn và router ở các mức τ.

Một điểm là Pareto nếu không điểm nào khác vừa rẻ hơn (hoặc bằng) vừa đúng nhiều hơn (hoặc bằng) mà khác nó.
Vẽ 2 hình: (1) tiền × % đúng, (2) trễ ước tính × % đúng. Cần matplotlib (extras `dev`).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .. import paths
from .router_vs_single import TAUS, load_test_matrix, short, simulate_router


def pareto_points(d: dict[str, Any] | None = None, taus: list[float] | None = None) -> dict[str, Any]:
    d = d or load_test_matrix()
    taus = taus or np.round(np.arange(0.30, 0.996, 0.01), 2).tolist()
    n = len(d["ids"])
    idx = np.arange(n)
    pts = []
    for j, m in enumerate(d["order"]):
        pts.append({"kind": "single", "name": short(m), "model": m, "acc": float(d["Y"][:, j].mean()),
                    "cost_usd": float(d["C"][:, j].sum()), "latency_s": float(np.nanmean(d["L"][:, j]))})
    for t in taus:
        ch = simulate_router(d["P"], t)
        pts.append({"kind": "router", "name": f"τ={t:.2f}", "tau": float(t), "acc": float(d["Y"][idx, ch].mean()),
                    "cost_usd": float(d["C"][idx, ch].sum()), "latency_s": float(np.nanmean(d["L"][idx, ch]))})
    ok_any = d["Y"].any(1)
    och = np.where(ok_any, d["Y"].argmax(1), 0)
    pts.append({"kind": "oracle", "name": "Oracle", "acc": float(ok_any.mean()),
                "cost_usd": float(d["C"][idx, och].sum()), "latency_s": float(np.nanmean(d["L"][idx, och]))})
    for key in ("cost_usd", "latency_s"):
        for p in pts:
            if p["kind"] == "oracle":
                p[f"pareto_{key}"] = False
                continue
            p[f"pareto_{key}"] = not any(
                (q["kind"] != "oracle") and (q[key] <= p[key]) and (q["acc"] >= p["acc"]) and
                (q[key] < p[key] or q["acc"] > p["acc"]) for q in pts)
    return {"n_test": n, "ref_cost_usd": float(d["C"][:, d["order"].index("chat-gemini-4-carbon")].sum()), "points": pts}


def plot_pareto(out_dir: Path | None = None) -> list[Path]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir = Path(out_dir or (paths.ROOT / "docs" / "figures"))
    out_dir.mkdir(parents=True, exist_ok=True)
    res = pareto_points()
    pts = res["points"]
    singles = [p for p in pts if p["kind"] == "single"]
    routers = sorted([p for p in pts if p["kind"] == "router"], key=lambda p: p["tau"])
    marked = {p["name"] for p in routers if round(p["tau"], 2) in (0.50, 0.80, 0.85, 0.95, 0.98)}
    files = []
    for key, xlabel, fname in (("cost_usd", "Tiền cho 305 câu (USD, thang log)", "pareto_tien_dung.png"),
                               ("latency_s", "Độ trễ ước tính trung bình mỗi câu (s)", "pareto_tre_dung.png")):
        fig, ax = plt.subplots(figsize=(9, 6), dpi=140)
        ax.plot([p[key] for p in routers], [100 * p["acc"] for p in routers], "-", color="#1f77b4", lw=1.5,
                label="Router (quét τ 0,30 → 0,99)")
        for p in routers:
            if p["name"] in marked:
                ax.scatter(p[key], 100 * p["acc"], color="#1f77b4", s=45, zorder=4)
                ax.annotate(p["name"], (p[key], 100 * p["acc"]), textcoords="offset points", xytext=(5, -10), fontsize=8,
                            color="#1f77b4")
        for p in singles:
            front = p[f"pareto_{key}"]
            ax.scatter(p[key], 100 * p["acc"], color="#d62728" if front else "#7f7f7f", s=55, marker="s", zorder=3)
            ax.annotate(p["name"], (p[key], 100 * p["acc"]), textcoords="offset points", xytext=(5, 4), fontsize=8)
        orc = next(p for p in pts if p["kind"] == "oracle")
        ax.scatter(orc[key], 100 * orc["acc"], color="#2ca02c", marker="*", s=160, zorder=5, label="Oracle (biết trước đúng/sai)")
        if key == "cost_usd":
            ax.set_xscale("log")
        ax.set_xlabel(xlabel)
        ax.set_ylabel("% câu đúng trên 305 câu test")
        ax.set_title("Pareto chi phí × chất lượng" if key == "cost_usd" else "Pareto độ trễ × chất lượng (trễ là ước tính)")
        ax.grid(alpha=0.3)
        ax.scatter([], [], color="#d62728", marker="s", label="Model đơn trên biên Pareto")
        ax.scatter([], [], color="#7f7f7f", marker="s", label="Model đơn bị trội")
        ax.legend(loc="lower right", fontsize=8)
        fig.tight_layout()
        f = out_dir / fname
        fig.savefig(f)
        plt.close(fig)
        files.append(f)
    (out_dir / "pareto_points.json").write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    files.append(out_dir / "pareto_points.json")
    return files
