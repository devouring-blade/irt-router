"""Chia 5 bộ đánh giá CHỈ trên X (câu train có đủ 12 ô thật). Y (câu train còn thiếu ô) luôn ở phần train.

- Phân tầng theo: nhóm hành vi × ngôn ngữ × dễ/khó (dễ = cả 5 model yếu đều đúng). Câu cùng group_id luôn cùng bộ.
- Lượt k: đánh giá bộ k; train = 4 bộ X còn lại + Y, TRỪ các câu Y cùng group_id với câu X của bộ k (chống rò).
- seed 42. Ghi data/router/v1/folds_x.json; in bảng tỉ lệ từng bộ.
Chạy: .venv/Scripts/python.exe scripts/router/v1/make_folds_x.py
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold

ROOT = Path(__file__).resolve().parents[3]
V1 = ROOT / "data/gateway/v1"
OUT = ROOT / "data/router/v1/folds_x.json"
WEAK = ["qwen-flash", "gpt-5.6-luna", "gemini-3.1-flash-lite", "deepseek-v4-flash", "chat-claude-haiku-5-5"]
N_MODELS = 12
K = 5


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    req = {r["id"]: r for r in map(json.loads, open(V1 / "requests.jsonl", encoding="utf-8"))}
    cells = defaultdict(dict)
    for l in open(V1 / "matrix.jsonl", encoding="utf-8"):
        c = json.loads(l)
        if req[c["item_id"]]["split"] == "train":
            cells[c["item_id"]][c["model"]] = c["pass"]
    train = sorted(i for i, r in req.items() if r["split"] == "train")
    X = [i for i in train if len(cells[i]) == N_MODELS]
    Y = [i for i in train if len(cells[i]) != N_MODELS]
    easy = {i: all(cells[i].get(w) is True for w in WEAK) for i in train}
    grp = lambda i: req[i]["provenance"]["irt_operation"]  # noqa: E731
    lang = lambda i: req[i]["meta"]["language"]  # noqa: E731
    gid = lambda i: req[i]["provenance"]["group_id"]  # noqa: E731

    strata = np.array([f"{grp(i)}|{lang(i)}|{'de' if easy[i] else 'kho'}" for i in X])
    groups = np.array([gid(i) for i in X])
    sgk = StratifiedGroupKFold(n_splits=K, shuffle=True, random_state=42)
    fold_of = {}
    for k, (_, te) in enumerate(sgk.split(np.zeros(len(X)), strata, groups)):
        for j in te:
            fold_of[X[j]] = k
    # kiểm: cùng group_id cùng bộ
    g2f = defaultdict(set)
    for i, k in fold_of.items():
        g2f[gid(i)].add(k)
    assert all(len(v) == 1 for v in g2f.values()), "group_id bị tách giữa các bộ"

    y_excluded = {k: sorted(i for i in Y if gid(i) in g2f and k in g2f[gid(i)]) for k in range(K)}
    rounds = []
    for k in range(K):
        ev = [i for i in X if fold_of[i] == k]
        ex = set(y_excluded[k])
        tr = [i for i in X if fold_of[i] != k] + [i for i in Y if i not in ex]
        assert not ({gid(i) for i in ev} & {gid(i) for i in tr}), "rò group_id"
        rounds.append({"fold": k, "eval": ev, "train": sorted(tr), "y_excluded": y_excluded[k]})
    OUT.write_text(json.dumps({"seed": 42, "n_x": len(X), "n_y": len(Y), "fold_of_x": fold_of,
                               "rounds": rounds}, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"X = {len(X)}, Y = {len(Y)}")
    print("\n| Bộ | Đánh giá | Train | Y tạm loại |\n|---|---|---|---|")
    for r in rounds:
        print(f"| {r['fold'] + 1} | {len(r['eval'])} | {len(r['train'])} | {len(r['y_excluded'])} |")

    def table(name, key, cats=None):
        allc = Counter(key(i) for i in X)
        cats = cats or [c for c, _ in allc.most_common()]
        print(f"\n### {name} (% trong bộ; cột cuối: toàn X)\n| Loại | " + " | ".join(f"Bộ {k + 1}" for k in range(K)) + " | X |")
        print("|---|" + "---|" * (K + 1))
        for c in cats:
            row = []
            for k in range(K):
                ev = [i for i in X if fold_of[i] == k]
                row.append(f"{100 * sum(key(i) == c for i in ev) / len(ev):.1f}")
            print(f"| {c} | " + " | ".join(row) + f" | {100 * allc[c] / len(X):.1f} |")

    table("Nhóm", grp)
    table("Ngôn ngữ", lang)
    table("Dễ/khó", lambda i: "dễ" if easy[i] else "khó")
    table("Lĩnh vực", lambda i: req[i]["meta"].get("domain"))
    print(f"\nĐã ghi {OUT}")


if __name__ == "__main__":
    main()
