"""Bước 4: Tính chi phí (quy đổi theo giá chính hãng & Mục 13.5 BAO_CAO_IRT.md) và độ trễ ước tính mỗi ô.

Quy tắc bắt buộc:
  - Chi phí: giá chính hãng trong data/router/models.yaml × token.
    + Ô API có prompt_tokens / completion_tokens: dùng token thật.
    + Ô chat / replay_chat (không có token API): ước token từ số ký tự theo đúng hệ số ký tự/token
      hiệu chỉnh trên các ô API một lượt không tool của gpt-5.6-luna (Mục 13.5 BAO_CAO_IRT.md). Ghi rõ là quy đổi.
  - Độ trễ: dùng data/gateway/latency_public.json (Artificial Analysis, API chính hãng, effort medium;
    qwen-flash là số gần đúng từ TrustedRouter/OpenRouter).
    + Độ trễ ước tính mỗi ô = ttfat_s + token_trả_lời / tok_s.
    + TUYỆT ĐỐI KHÔNG dùng latency_s trong matrix.jsonl.
  - Để chạy thật: độ dài trả lời dự đoán = trung vị token trả lời của model đó theo nhóm, tính CHỈ trên split='train'.

Đầu ra:
  - data/router/v1/cost_latency_table.json (thống kê model, thứ tự rẻ->đắt trên train, trung vị token trả lời theo nhóm)
  - data/router/v1/cell_cost_latency.npz   (ma trận chi phí, token trả lời, độ trễ ước tính của toàn bộ ô để đánh giá OOF & test)
"""
from __future__ import annotations

import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from request_utils import parse_request_parts  # noqa: E402

V1_DIR = ROOT / "data" / "gateway" / "v1"
MODELS_YAML = ROOT / "data" / "router" / "models.yaml"
LATENCY_PUBLIC = ROOT / "data" / "gateway" / "latency_public.json"
OUT_DIR = ROOT / "data" / "router" / "v1"

LATENCY_DISCLAIMER = (
    "độ trễ ước tính từ số đo công bố trên API chính hãng (Artificial Analysis), không phải đo trực tiếp"
)

ALL_12_MODELS = [
    "chat-claude-haiku-5-5",
    "chat-claude-opus-5-5",
    "chat-claude-sonnet-5-5",
    "chat-gemini-4-carbon",
    "chat-gemini-4-hydrogen",
    "chat-gemini-4-neon",
    "chat-gpt-6.2-astra",
    "chat-gpt-6.2-sol",
    "deepseek-v4-flash",
    "gemini-3.1-flash-lite",
    "gpt-5.6-luna",
    "qwen-flash",
]
EVAL_11_MODELS = [m for m in ALL_12_MODELS if m != "chat-gpt-6.2-astra"]
GROUPS = ["Biến đổi", "Hành động", "Kiến thức", "Suy luận", "Sáng tạo", "Đọc"]

_VI_CHARS = set("ăâđêôơưàáạảãằắặẳẵầấậẩẫèéẹẻẽềếệểễìíịỉĩòóọỏõồốộổỗờớợởỡùúụủũừứựửữỳýỵỷỹ")


def is_vi_muc13_5(s: str | None) -> bool:
    """Đúng quy tắc Mục 13.5 BAO_CAO_IRT.md: > 1% ký tự là chữ có dấu tiếng Việt."""
    if not s:
        return False
    low = s.lower()
    return sum(c in _VI_CHARS for c in low) / max(len(low), 1) > 0.01


def load_official_prices() -> dict[str, dict[str, Any]]:
    raw = yaml.safe_load(MODELS_YAML.read_text(encoding="utf-8"))["models"]
    by_name = {m["name"]: m for m in raw}
    out: dict[str, dict[str, Any]] = {}
    for m in ALL_12_MODELS:
        base = m[5:] if m.startswith("chat-") else m
        if base in by_name:
            rec = by_name[base]
            out[m] = {
                "pricing_key": base,
                "vendor": rec["vendor"],
                "price_in_per_1m": float(rec["price_in"]),
                "price_out_per_1m": float(rec["price_out"]),
                "price_note": None,
            }
        elif base == "gemini-4-neon":
            rec = by_name["gemini-4-carbon"]
            out[m] = {
                "pricing_key": "gemini-4-carbon (mượn giá theo Mục 13.5 BAO_CAO_IRT.md)",
                "vendor": "google",
                "price_in_per_1m": float(rec["price_in"]),
                "price_out_per_1m": float(rec["price_out"]),
                "price_note": "chat-gemini-4-neon chưa có giá riêng trong models.yaml; quy đổi theo giá gemini-4-carbon (4.0/20.0 USD/1M).",
            }
        else:
            raise KeyError(f"Không tìm thấy giá cho {m} trong models.yaml")
    return out


def calibrate_chars_per_token(
    req_by_id: dict[str, dict[str, Any]],
    cells: list[dict[str, Any]],
) -> dict[str, float]:
    """Hiệu chỉnh hệ số ký tự/token trên các ô API một lượt, không tool của gpt-5.6-luna (Mục 13.5)."""
    acc = {k: [0.0, 0.0] for k in ("in_vi", "in_en", "out_vi", "out_en")}
    for c in cells:
        if c["model"] != "gpt-5.6-luna" or c.get("via") != "api" or not c.get("prompt_tokens"):
            continue
        req_row = req_by_id.get(c["item_id"])
        if not req_row:
            continue
        parsed = parse_request_parts(req_row)
        if parsed["tools"] or int(c.get("n_turns") or 1) != 1:
            continue
        q = parsed["full_question"]
        k_in = "vi" if is_vi_muc13_5(q) else "en"
        acc["in_" + k_in][0] += len(q)
        acc["in_" + k_in][1] += float(c["prompt_tokens"])

        resp = c.get("response") or ""
        if resp and c.get("completion_tokens") and not c.get("reasoning_tokens"):
            k_out = "vi" if is_vi_muc13_5(resp) else "en"
            acc["out_" + k_out][0] += len(resp)
            acc["out_" + k_out][1] += float(c["completion_tokens"])

    return {k: float(v[0] / v[1]) for k, v in acc.items()}


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    reqs = [json.loads(l) for l in (V1_DIR / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    cells = [json.loads(l) for l in (V1_DIR / "matrix.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    lat_pub = json.loads(LATENCY_PUBLIC.read_text(encoding="utf-8"))["models"]
    prices = load_official_prices()

    req_by_id = {r["id"]: r for r in reqs}
    cpt = calibrate_chars_per_token(req_by_id, cells)
    print(f"[step4] Hệ số ký tự/token (Mục 13.5, hiệu chỉnh trên gpt-5.6-luna API): { {k: round(v, 3) for k, v in cpt.items()} }", flush=True)

    def est_tok(text: str | None, kind: str = "in") -> float:
        if not text:
            return 0.0
        lang = "vi" if is_vi_muc13_5(text) else "en"
        return float(len(text)) / cpt[f"{kind}_{lang}"]

    # Tính trước số token đầu vào ước tính từ chữ request cho mọi câu (dùng cho ô chat và lúc chạy thật)
    item_ids = [r["id"] for r in reqs]
    id_to_idx = {it: i for i, it in enumerate(item_ids)}
    model_to_idx = {m: j for j, m in enumerate(ALL_12_MODELS)}
    N = len(item_ids)
    M = len(ALL_12_MODELS)

    req_est_in_tok = np.zeros(N, dtype=np.float64)
    splits = []
    item_groups = []
    for i, r in enumerate(reqs):
        parsed = parse_request_parts(r)
        qin = est_tok(parsed["full_question"], "in")
        if parsed["tools"]:
            qin += est_tok(json.dumps(parsed["tools"], ensure_ascii=False), "in")
        req_est_in_tok[i] = qin
        splits.append(r["split"])
        item_groups.append(r["provenance"]["irt_operation"])

    has_real_cell = np.zeros((N, M), dtype=bool)
    has_api_tokens = np.zeros((N, M), dtype=bool)
    pass_mat = np.full((N, M), np.nan, dtype=np.float64)
    in_tok_mat = np.full((N, M), np.nan, dtype=np.float64)
    out_tok_mat = np.full((N, M), np.nan, dtype=np.float64)
    cost_usd_mat = np.full((N, M), np.nan, dtype=np.float64)
    latency_s_mat = np.full((N, M), np.nan, dtype=np.float64)

    for c in cells:
        i = id_to_idx[c["item_id"]]
        j = model_to_idx[c["model"]]
        m = c["model"]
        has_real_cell[i, j] = True
        pass_mat[i, j] = 1.0 if c["pass"] is True else 0.0

        pt = c.get("prompt_tokens")
        ct = c.get("completion_tokens")
        if pt is not None and ct is not None:
            ti = float(pt)
            to = float(ct)
            has_api_tokens[i, j] = True
        else:
            qin = req_est_in_tok[i]
            nt = int(c.get("n_turns") or 1)
            if c.get("via") == "replay_chat":
                ti = qin * nt * 1.5
                to = est_tok(c.get("response") or "", "out") + 60.0 * nt
            else:
                ti = qin
                to = est_tok(c.get("response") or "", "out")

        pi = prices[m]["price_in_per_1m"]
        po = prices[m]["price_out_per_1m"]
        cost_usd_mat[i, j] = (ti * pi + to * po) / 1e6
        in_tok_mat[i, j] = ti
        out_tok_mat[i, j] = to

        ttfat = float(lat_pub[m]["ttfat_s"])
        tok_s = float(lat_pub[m]["tok_s"])
        latency_s_mat[i, j] = ttfat + to / tok_s

    # Chỉ tính thống kê tham chiếu & trung vị token trả lời theo nhóm trên split='train' (chống rò test tuyệt đối)
    is_train = np.array([s == "train" for s in splits], dtype=bool)

    median_out_tokens_by_model_group: dict[str, dict[str, float]] = {}
    models_summary: dict[str, dict[str, Any]] = {}

    for j, m in enumerate(ALL_12_MODELS):
        tr_mask = is_train & has_real_cell[:, j]
        tr_costs = cost_usd_mat[tr_mask, j]
        tr_in = in_tok_mat[tr_mask, j]
        tr_out = out_tok_mat[tr_mask, j]
        tr_lat = latency_s_mat[tr_mask, j]
        n_real_tr = int(tr_mask.sum())
        n_api_tr = int((tr_mask & has_api_tokens[:, j]).sum())
        n_est_tr = n_real_tr - n_api_tr

        med_all = float(np.median(tr_out)) if n_real_tr > 0 else 250.0
        by_g: dict[str, float] = {}
        for g in GROUPS:
            g_mask = tr_mask & np.array([ig == g for ig in item_groups], dtype=bool)
            by_g[g] = float(np.median(out_tok_mat[g_mask, j])) if np.any(g_mask) else med_all
        median_out_tokens_by_model_group[m] = by_g

        if n_est_tr == 0:
            tok_src = "api_exact_tokens"
        elif n_api_tr == 0:
            tok_src = "chat_converted_from_chars_muc13_5"
        else:
            tok_src = "mixed_api_exact_and_chat_converted_muc13_5"

        models_summary[m] = {
            "model": m,
            "vendor": prices[m]["vendor"],
            "pricing_key": prices[m]["pricing_key"],
            "price_in_per_1m": prices[m]["price_in_per_1m"],
            "price_out_per_1m": prices[m]["price_out_per_1m"],
            "price_note": prices[m]["price_note"],
            "token_source": tok_src,
            "is_converted_cost": n_est_tr > 0,
            "n_train_real_cells": n_real_tr,
            "n_train_api_token_cells": n_api_tr,
            "n_train_converted_token_cells": n_est_tr,
            "mean_prompt_tokens_train": float(np.mean(tr_in)),
            "mean_completion_tokens_train": float(np.mean(tr_out)),
            "median_completion_tokens_train": med_all,
            "median_completion_tokens_by_group_train": by_g,
            "mean_cost_usd_train": float(np.mean(tr_costs)),
            "median_cost_usd_train": float(np.median(tr_costs)),
            "ttfat_s": float(lat_pub[m]["ttfat_s"]),
            "tok_s": float(lat_pub[m]["tok_s"]),
            "latency_variant": lat_pub[m].get("variant"),
            "latency_approx_note": lat_pub[m].get("approx"),
            "mean_est_latency_s_train": float(np.mean(tr_lat)),
            "median_est_latency_s_train": float(np.median(tr_lat)),
            "p90_est_latency_s_train": float(np.percentile(tr_lat, 90)),
        }

    order_11 = sorted(EVAL_11_MODELS, key=lambda m: (models_summary[m]["mean_cost_usd_train"], m))
    for rk, m in enumerate(order_11, start=1):
        models_summary[m]["rank_cheap_to_expensive_11"] = rk
    # 2026-12-08: thứ tự 12 model (có Astra) cho router 12 model
    order_12 = sorted(ALL_12_MODELS, key=lambda m: (models_summary[m]["mean_cost_usd_train"], m))

    table_obj = {
        "cost_note": (
            "Chi phí tính theo đơn giá chính hãng (data/router/models.yaml, USD/1M token). "
            "Ô chạy qua API dùng prompt_tokens và completion_tokens thật; ô chạy qua chat/replay_chat "
            "(7 model chat-* và 658 ô new_v1 của gpt-5.6-luna) là CHI PHÍ QUY ĐỔI từ số ký tự theo đúng "
            "phương pháp Mục 13.5 của BAO_CAO_IRT.md. Ô không có câu trả lời thật giữ giá trị NaN (không điền)."
        ),
        "latency_note": LATENCY_DISCLAIMER,
        "chars_per_token_muc13_5": cpt,
        "order_cheap_to_expensive_11": order_11,
        "order_cheap_to_expensive_12": order_12,
        "models": models_summary,
        "median_out_tokens_by_model_group_train": median_out_tokens_by_model_group,
    }
    table_path = OUT_DIR / "cost_latency_table.json"
    table_path.write_text(json.dumps(table_obj, ensure_ascii=False, indent=2), encoding="utf-8")

    npz_path = OUT_DIR / "cell_cost_latency.npz"
    np.savez_compressed(
        npz_path,
        item_ids=np.asarray(item_ids, dtype="U64"),
        splits=np.asarray(splits, dtype="U16"),
        groups=np.asarray(item_groups, dtype="U32"),
        models=np.asarray(ALL_12_MODELS, dtype="U32"),
        req_est_in_tok=req_est_in_tok.astype(np.float32),
        has_real_cell=has_real_cell,
        has_api_tokens=has_api_tokens,
        pass_mat=pass_mat.astype(np.float32),
        in_tok_mat=in_tok_mat.astype(np.float32),
        out_tok_mat=out_tok_mat.astype(np.float32),
        cost_usd_mat=cost_usd_mat.astype(np.float64),
        latency_s_mat=latency_s_mat.astype(np.float64),
    )

    print("\n[step4] Thứ tự 11 model từ rẻ -> đắt trên train (chi phí quy đổi USD/request & độ trễ ước tính trung vị):")
    for m in order_11:
        s = models_summary[m]
        print(
            f"  {s['rank_cheap_to_expensive_11']:2d}. {m:26s} | "
            f"${s['mean_cost_usd_train']:.6f}/req ({s['token_source']}) | "
            f"ttfat={s['ttfat_s']:5.2f}s, tok/s={s['tok_s']:3.0f}, med_lat={s['median_est_latency_s_train']:5.2f}s",
            flush=True,
        )
    print(f"[step4] Đã lưu {table_path} và {npz_path}", flush=True)


if __name__ == "__main__":
    main()
