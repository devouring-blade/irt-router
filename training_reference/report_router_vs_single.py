"""Bảng so sánh router với việc chỉ dùng một model (chỉ ô thật, không điền).

- Train (OOF): P từ data/router/v1/oof/<cấu hình chốt>.npz, chỉ trên X (câu train đủ 12 ô thật).
- Test: gọi hàm table() với P của model cuối trên 305 câu test (dùng ở bước test).
Router với τ: chọn model rẻ nhất có P >= τ; không model nào đạt thì chọn P lớn nhất.
Oracle: model rẻ nhất làm đúng thật (câu không model nào đúng: tính sai, tiền của model rẻ nhất).
Chạy (train): .venv/Scripts/python.exe scripts/router/v1/report_router_vs_single.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
D = ROOT / "data/router/v1"
TAUS = [0.50, 0.60, 0.70, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
REF = "chat-gemini-4-carbon"
SHORT = {"chat-claude-haiku-5-5": "Haiku", "qwen-flash": "Qwen", "gemini-3.1-flash-lite": "Flash-Lite",
         "gpt-5.6-luna": "Luna", "deepseek-v4-flash": "DeepSeek", "chat-gemini-4-hydrogen": "Hydrogen",
         "chat-gpt-6.2-sol": "Sol", "chat-claude-sonnet-5-5": "Sonnet", "chat-gemini-4-neon": "Neon",
         "chat-claude-opus-5-5": "Opus", "chat-gemini-4-carbon": "Carbon", "chat-gpt-6.2-astra": "Astra"}


def table(P, Y, C, order, title, note):
    """P, Y, C: [n, 12] theo thứ tự `order` (rẻ -> đắt). Trả về chuỗi markdown."""
    n = len(P)
    ref = order.index(REF)
    ref_cost = C[:, ref].sum()
    rows = []

    def row(name, ok, cost, use=""):
        rows.append(f"| {name} | {int(ok)} | {100 * ok / n:.1f}% | {cost:.4f} | {100 * cost / ref_cost:.1f}% | {use} |")

    for j, m in enumerate(order):
        row(SHORT[m], Y[:, j].sum(), C[:, j].sum())
    idx = np.arange(n)
    fb = P.argmax(1)
    for t in TAUS:
        ge = P >= t
        ch = np.where(ge.any(1), ge.argmax(1), fb)
        cnt = Counter(ch.tolist())
        use = ", ".join(f"{SHORT[order[j]]} {100 * c / n:.0f}%" for j, c in cnt.most_common(3))
        row(f"**Router τ={t:.2f}**", Y[idx, ch].sum(), C[idx, ch].sum(), use)
    ok_any = Y.any(1)
    och = np.where(ok_any, Y.argmax(1), 0)
    row("Oracle", ok_any.sum(), C[idx, och].sum())
    head = [f"## {title}", "", note, "",
            "| Cách | Đúng | % đúng | Tiền (USD) | % tiền so với Carbon | Model dùng nhiều nhất |",
            "|---|---|---|---|---|---|"]
    return "\n".join(head + rows) + "\n"


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    chosen = json.loads((D / "predictor_chosen.json").read_text(encoding="utf-8"))["chosen_config"]
    oof = np.load(D / "oof" / f"{chosen}.npz")
    sys.path.insert(0, str(Path(__file__).parent))
    from step3_experiments import MODELS_11 as MODELS  # 12 model (tên biến cũ)
    order = json.loads((D / "cost_latency_table.json").read_text(encoding="utf-8"))["order_cheap_to_expensive_12"]
    ccl = np.load(D / "cell_cost_latency.npz")
    all_ids = json.loads((D / "ids.json").read_text(encoding="utf-8"))
    pos = {it: i for i, it in enumerate(all_ids)}
    cm = [str(x) for x in ccl["models"]]
    ids = [str(x) for x in oof["item_ids"]]
    rows = np.array([pos[i] for i in ids])
    real = ccl["has_real_cell"][rows][:, [cm.index(m) for m in order]].astype(bool)
    X = real.all(1)
    P = oof["P"][:, [MODELS.index(m) for m in order]][X].astype(np.float64)
    Y = ccl["pass_mat"][rows][:, [cm.index(m) for m in order]][X].astype(bool)
    C = ccl["cost_usd_mat"][rows][:, [cm.index(m) for m in order]][X].astype(np.float64)
    assert not np.isnan(P).any() and not np.isnan(C).any()
    fold = oof["fold"][X]
    note = (f"OOF 5 lượt, {len(P)} câu X (đủ 12 ô thật), mỗi câu được đánh giá đúng 1 lần bởi bộ đoán chưa thấy nó. "
            f"Số câu đánh giá từng lượt: {dict(sorted(Counter(fold.tolist()).items()))}. Tiền = chi phí quy đổi thật của các ô.")
    md = table(P, Y, C, order, "Train (OOF): router so với dùng một model", note)
    out = ROOT / "reports/router/v1_retrain/BANG_TRAIN_12.md"
    out.write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
