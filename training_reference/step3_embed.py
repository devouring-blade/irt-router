"""Bước 3 (Embedding Vòng A & Vòng B): Tính và lưu embedding một lần ra data/router/v1/emb/, chạy 1 luồng CPU, bảo vệ ổ C.

Mỗi cấu hình chạy trong tiến trình con riêng (--worker) để giải phóng 100% RAM sau khi xong.
Có pilot 50 câu (10 câu dài nhất + 40 câu phân tầng trên train) để kiểm ngân sách RAM <= 6 GB và thời gian <= 3 giờ
trước khi embed toàn bộ 3.865 câu (đặc biệt bắt buộc cho A4 BAAI/bge-m3 8.192 token).
"""
from __future__ import annotations

import argparse
import ctypes
import datetime as dt
import gc
import json
import os
import subprocess
import sys
import time
from ctypes import wintypes
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(HERE))

import env_guard  # noqa: E402

env_guard.setup_env(num_threads=1)

import numpy as np  # noqa: E402

V1_DIR = ROOT / "data" / "gateway" / "v1"
OUT_DIR = ROOT / "data" / "router" / "v1"
EMB_DIR = OUT_DIR / "emb"
IDS_PATH = OUT_DIR / "ids.json"

MAX_RAM_GB = 6.0
MAX_PROJECTED_SECONDS = 3 * 3600.0  # 3 giờ

MODEL_CATALOG: dict[str, dict[str, Any]] = {
    "e5_base": {
        "hf_model": "intfloat/multilingual-e5-base",
        "max_length": 512,
        "prefix": "query: ",
        "pooling": "mean",
        "trust_remote_code": False,
        "token_budget": 2048,
        "max_bs": 16,
    },
    "e5_small": {
        "hf_model": "intfloat/multilingual-e5-small",
        "max_length": 512,
        "prefix": "query: ",
        "pooling": "mean",
        "trust_remote_code": False,
        "token_budget": 3072,
        "max_bs": 24,
    },
    "gte_base": {
        "hf_model": "Alibaba-NLP/gte-multilingual-base",
        "revision": "9bbca17d9273fd0d03d5725c7a4b0f6b45142062",
        "max_length": 8192,
        "prefix": "",
        "pooling": "cls",
        "trust_remote_code": True,
        "token_budget": 1536,
        "max_bs": 8,
    },
    "bge_m3": {
        "hf_model": "BAAI/bge-m3",
        "max_length": 8192,
        "prefix": "",
        "pooling": "cls",
        "trust_remote_code": False,
        "token_budget": 1024,
        "max_bs": 4,
    },
}

ROUND_A_SPECS = [
    ("A1_e5_base", "e5_base", "B1"),
    ("A2_e5_small", "e5_small", "B1"),
    ("A3_gte_base", "gte_base", "B1"),
    ("A4_bge_m3", "bge_m3", "B1"),
]


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", wintypes.c_size_t if hasattr(wintypes, "c_size_t") else ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


_psapi = ctypes.WinDLL("psapi.dll")
_kernel32 = ctypes.WinDLL("kernel32.dll")
_kernel32.GetCurrentProcess.restype = wintypes.HANDLE
_psapi.GetProcessMemoryInfo.argtypes = [
    wintypes.HANDLE,
    ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
    wintypes.DWORD,
]
_psapi.GetProcessMemoryInfo.restype = wintypes.BOOL


def get_ram_mb() -> tuple[float, float]:
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(counters)
    ok = _psapi.GetProcessMemoryInfo(_kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb)
    if not ok:
        return 0.0, 0.0
    return counters.WorkingSetSize / (1024 * 1024), counters.PeakWorkingSetSize / (1024 * 1024)


def load_hf_encoder(hf_model: str, trust_remote_code: bool = False, revision: str | None = None):
    import torch
    from huggingface_hub import snapshot_download
    from transformers import AutoConfig, AutoModel, AutoTokenizer

    env_guard.enforce_torch_single_thread()

    if trust_remote_code:
        try:
            tokenizer = AutoTokenizer.from_pretrained(hf_model, revision=revision, trust_remote_code=True, local_files_only=True)
            model = AutoModel.from_pretrained(hf_model, revision=revision, trust_remote_code=True, torch_dtype=torch.float32, local_files_only=True)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(hf_model, revision=revision, trust_remote_code=True)
            model = AutoModel.from_pretrained(hf_model, revision=revision, trust_remote_code=True, torch_dtype=torch.float32)
        tokenizer.model_max_length = 10**9
        model.eval()
        env_guard.enforce_torch_single_thread()
        return tokenizer, model

    allow = [
        "config.json",
        "pytorch_model.bin",
        "model.safetensors",
        "tokenizer*",
        "sentencepiece*",
        "special_tokens_map.json",
        "vocab*",
        "merges.txt",
    ]
    try:
        snap_dir = Path(snapshot_download(hf_model, allow_patterns=allow, local_files_only=True))
    except Exception:
        snap_dir = Path(snapshot_download(hf_model, allow_patterns=allow))

    tokenizer = AutoTokenizer.from_pretrained(snap_dir)
    tokenizer.model_max_length = 10**9

    bin_path = snap_dir / "pytorch_model.bin"
    if bin_path.exists():
        cfg = AutoConfig.from_pretrained(snap_dir)
        with torch.device("meta"):
            model = AutoModel.from_config(cfg)
        sd = torch.load(bin_path, map_location="cpu", weights_only=True, mmap=True)
        model.load_state_dict(sd, strict=False, assign=True)
        if hasattr(model, "embeddings"):
            emb = model.embeddings
            if hasattr(emb, "position_ids") and emb.position_ids.device.type == "meta":
                pos = torch.arange(cfg.max_position_embeddings, dtype=torch.long).expand((1, -1))
                emb.register_buffer("position_ids", pos, persistent=False)
            if hasattr(emb, "token_type_ids") and emb.token_type_ids.device.type == "meta":
                tt = torch.zeros((1, cfg.max_position_embeddings), dtype=torch.long)
                emb.register_buffer("token_type_ids", tt, persistent=False)
    else:
        model = AutoModel.from_pretrained(snap_dir, torch_dtype=torch.float32)
    model.eval()
    env_guard.enforce_torch_single_thread()
    return tokenizer, model


def pool_hidden(last_hidden, attn_mask, pooling: str):
    import torch

    if pooling == "cls":
        return last_hidden[:, 0]
    masked = last_hidden.masked_fill(~attn_mask[..., None].bool(), 0.0)
    return masked.sum(dim=1) / attn_mask.sum(dim=1)[..., None].clamp(min=1e-9)


def build_chunks_for_mode(
    parsed_list: list[dict[str, Any]],
    tokenizer: Any,
    mspec: dict[str, Any],
    b_mode: str,
) -> tuple[list[list[list[int]]], int, list[list[list[int]]] | None, list[bool] | None]:
    """Tạo danh sách token chunks theo chế độ Vòng B:
      - B1: cả request nối lại, cắt đầu tại max_length
      - B2: đầu + cuối (nửa giới hạn token đầu + nửa cuối; nếu model 8192 token dùng cửa sổ 512 = 256 đầu + 256 cuối để kiểm hiệu quả nén đầu-cuối)
      - B3: tách 2 vector rồi nối: vec1 = user_q_only, vec2 = rest_text (rỗng -> vector 0)
      - B4: chia khúc cả request (khúc 512 token, tối đa 16 khúc = 8.160 token), trung bình vector các khúc
    """
    from request_utils import format_request_text

    prefix = mspec["prefix"]
    max_len = int(mspec["max_length"])
    cls_id = tokenizer.cls_token_id
    sep_id = tokenizer.sep_token_id

    if b_mode == "B3":
        q_texts = [(f"{prefix}{p['user_q_only']}" if prefix else p["user_q_only"]) for p in parsed_list]
        r_texts = [(f"{prefix}{p['rest_text']}" if (prefix and p["rest_text"]) else p["rest_text"]) for p in parsed_list]
        has_rest = [bool(p["rest_text"].strip()) for p in parsed_list]

        q_ids_all: list[list[int]] = []
        r_ids_all: list[list[int]] = []
        bs = 256
        for i in range(0, len(q_texts), bs):
            q_ids_all.extend(tokenizer(q_texts[i : i + bs], truncation=False, padding=False, add_special_tokens=True)["input_ids"])
            r_ids_all.extend(tokenizer(r_texts[i : i + bs], truncation=False, padding=False, add_special_tokens=True)["input_ids"])

        n_trunc = 0
        q_chunks: list[list[list[int]]] = []
        r_chunks: list[list[list[int]]] = []
        for qids, rids, hr in zip(q_ids_all, r_ids_all, has_rest):
            if len(qids) > max_len:
                n_trunc += 1
                qseq = qids[: max_len - 1] + [sep_id]
            else:
                qseq = qids
            q_chunks.append([qseq])
            if not hr:
                r_chunks.append([])
            else:
                if len(rids) > max_len:
                    n_trunc += 1
                    rseq = rids[: max_len - 1] + [sep_id]
                else:
                    rseq = rids
                r_chunks.append([rseq])
        return q_chunks, n_trunc, r_chunks, has_rest

    full_texts = [
        format_request_text(p["full_question"], p["tools"], p["choices"], prefix=prefix)
        for p in parsed_list
    ]
    full_ids_all: list[list[int]] = []
    bs = 256
    for i in range(0, len(full_texts), bs):
        full_ids_all.extend(
            tokenizer(full_texts[i : i + bs], truncation=False, padding=False, add_special_tokens=True)["input_ids"]
        )

    item_chunks: list[list[list[int]]] = []
    n_trunc = 0
    if b_mode == "B1":
        for ids in full_ids_all:
            if len(ids) > max_len:
                n_trunc += 1
                seq = ids[: max_len - 1] + [sep_id]
            else:
                seq = ids
            item_chunks.append([seq])
    elif b_mode in ("B2", "B2_128"):
        # B2_128: 64 đầu + 64 cuối = 128 token; B2 thường: nửa giới hạn token đầu + nửa cuối (512 với model >=512)
        eff_len = 128 if b_mode == "B2_128" else (512 if max_len > 512 else max_len)
        h_n = eff_len // 2
        t_n = eff_len - h_n
        for ids in full_ids_all:
            if len(ids) > eff_len:
                n_trunc += 1
                seq = ids[:h_n] + ids[-t_n:]
            else:
                seq = ids
            item_chunks.append([seq])
    elif b_mode == "B4":
        chunk_win = 512
        inner_max = chunk_win - 2
        max_chunks = 16
        for ids in full_ids_all:
            inner = ids[1:-1] if (len(ids) >= 2 and ids[0] == cls_id and ids[-1] == sep_id) else ids
            if not inner:
                item_chunks.append([[cls_id, sep_id]])
                continue
            chs = []
            for pos in range(0, len(inner), inner_max):
                if len(chs) >= max_chunks:
                    n_trunc += 1
                    break
                piece = inner[pos : pos + inner_max]
                chs.append([cls_id] + piece + [sep_id])
            item_chunks.append(chs)
    else:
        raise ValueError(f"Chế độ B không hợp lệ: {b_mode}")

    return item_chunks, n_trunc, None, None


def encode_chunk_list(
    model: Any,
    indices: list[int],
    item_chunks: list[list[list[int]]],
    pad_id: int,
    pooling: str,
    token_budget: int,
    max_bs: int,
    hidden_size: int,
) -> tuple[dict[int, np.ndarray], float]:
    import torch

    flat: list[tuple[int, list[int], int]] = []
    counts: dict[int, int] = {}
    for idx in indices:
        chs = item_chunks[idx]
        counts[idx] = len(chs)
        for seq in chs:
            flat.append((idx, seq, len(seq)))

    if not flat:
        return {idx: np.zeros(hidden_size, dtype=np.float32) for idx in indices}, get_ram_mb()[1]

    flat.sort(key=lambda x: x[2])
    batches: list[list[tuple[int, list[int], int]]] = []
    cur: list[tuple[int, list[int], int]] = []
    cur_max = 0
    for rec in flat:
        l = rec[2]
        if l > 768:
            if cur:
                batches.append(cur)
                cur = []
                cur_max = 0
            batches.append([rec])
            continue
        nm = max(cur_max, l)
        if cur and (len(cur) >= max_bs or (len(cur) + 1) * nm > token_budget):
            batches.append(cur)
            cur = [rec]
            cur_max = l
        else:
            cur.append(rec)
            cur_max = nm
    if cur:
        batches.append(cur)

    accum: dict[int, np.ndarray] = {}
    max_peak_mb = 0.0
    with torch.inference_mode():
        for b in batches:
            max_l = max(r[2] for r in b)
            bs = len(b)
            inp = torch.full((bs, max_l), pad_id, dtype=torch.long)
            msk = torch.zeros((bs, max_l), dtype=torch.long)
            for k, r in enumerate(b):
                seq = r[1]
                inp[k, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                msk[k, : len(seq)] = 1
            out = model(input_ids=inp, attention_mask=msk)
            pooled = pool_hidden(out.last_hidden_state, msk, pooling)
            arr = pooled.cpu().numpy().astype(np.float32)
            del out, pooled, inp, msk
            _, peak_mb = get_ram_mb()
            if peak_mb > max_peak_mb:
                max_peak_mb = peak_mb
            for k, r in enumerate(b):
                it_i = r[0]
                if it_i not in accum:
                    accum[it_i] = arr[k].copy()
                else:
                    accum[it_i] += arr[k]

    res: dict[int, np.ndarray] = {}
    for idx in indices:
        if counts.get(idx, 0) == 0 or idx not in accum:
            res[idx] = np.zeros(hidden_size, dtype=np.float32)
        else:
            v = accum[idx] / float(counts[idx])
            nrm = float(np.linalg.norm(v))
            if nrm > 0:
                v = v / nrm
            res[idx] = v.astype(np.float32)
    return res, max_peak_mb


def run_worker(cfg_name: str, model_key: str, b_mode: str, force: bool = False) -> None:
    import torch
    from request_utils import extract_all_features_from_parsed, parse_request_parts

    env_guard.enforce_torch_single_thread()
    EMB_DIR.mkdir(parents=True, exist_ok=True)

    done_p = EMB_DIR / f"{cfg_name}.DONE"
    skip_p = EMB_DIR / f"{cfg_name}.SKIPPED"
    npy_p = EMB_DIR / f"{cfg_name}.npy"
    meta_p = EMB_DIR / f"{cfg_name}.meta.json"
    ckpt_npy = EMB_DIR / f"{cfg_name}.ckpt.npy"
    ckpt_json = EMB_DIR / f"{cfg_name}.ckpt.json"

    if not force and (done_p.exists() or skip_p.exists()):
        print(f"[embed] {cfg_name} đã hoàn tất/bỏ qua trước đó.", flush=True)
        return

    mspec = MODEL_CATALOG[model_key]
    reqs = [json.loads(l) for l in (V1_DIR / "requests.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    parsed_list = [parse_request_parts(r) for r in reqs]
    n_items = len(reqs)

    print(f"\n{'='*70}\n[embed] Bắt đầu {cfg_name}: model={mspec['hf_model']}, max_len={mspec['max_length']}, mode={b_mode}, threads={torch.get_num_threads()}", flush=True)
    t_load0 = time.perf_counter()
    tokenizer, model = load_hf_encoder(
        mspec["hf_model"],
        trust_remote_code=mspec["trust_remote_code"],
        revision=mspec.get("revision"),
    )
    t_load = time.perf_counter() - t_load0
    hidden_size = int(model.config.hidden_size)
    out_dim = hidden_size * 2 if b_mode == "B3" else hidden_size
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    rss_load, peak_load = get_ram_mb()
    print(f"[{cfg_name}] Nạp model trong {t_load:.2f}s (dim={out_dim}, rss={rss_load:.1f} MB, peak={peak_load:.1f} MB)", flush=True)

    if peak_load > MAX_RAM_GB * 1024:
        reason = f"RAM đỉnh khi nạp model {peak_load:.1f} MB vượt ngưỡng {MAX_RAM_GB} GB"
        skip_p.write_text(json.dumps({"cfg": cfg_name, "reason": reason, "peak_ram_mb": peak_load}, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"[{cfg_name}] BỎ QUA: {reason}", flush=True)
        return

    q_chunks, n_trunc, r_chunks, has_rest = build_chunks_for_mode(parsed_list, tokenizer, mspec, b_mode)

    # Nếu đã có kết quả pilot_50 & bench_1thread từ lần chạy trước (trong meta_p hoặc skip_p) thì tái sử dụng
    cached_prev: dict[str, Any] = {}
    if skip_p.exists():
        try:
            cached_prev = json.loads(skip_p.read_text(encoding="utf-8"))
        except Exception:
            cached_prev = {}
    elif meta_p.exists():
        try:
            cached_prev = json.loads(meta_p.read_text(encoding="utf-8"))
        except Exception:
            cached_prev = {}

    if "pilot_50" in cached_prev and "bench_1thread" in cached_prev:
        pilot_info = cached_prev["pilot_50"]
        bench_1thread = cached_prev["bench_1thread"]
        pilot_peak_mb = float(pilot_info.get("pilot_peak_ram_mb", peak_load))
        projected_s = float(pilot_info.get("projected_full_s", 0.0))
        print(f"[{cfg_name}] Tái sử dụng pilot_50 & bench_1thread đã đo: {json.dumps(pilot_info, ensure_ascii=False)}", flush=True)
        print(f"[{cfg_name}] Suy luận batch=1 (đã đo): {json.dumps(bench_1thread)}", flush=True)
    else:
        # Chọn 50 câu TRAIN cho pilot (10 câu train dài nhất + 40 câu train phân tầng theo độ dài)
        train_indices = [i for i, r in enumerate(reqs) if r["split"] == "train"]
        work_lens = [
            sum(len(ch) for ch in q_chunks[i]) + (sum(len(ch) for ch in r_chunks[i]) if r_chunks else 0)
            for i in range(n_items)
        ]
        tr_sorted = sorted(train_indices, key=lambda i: work_lens[i])
        top10 = tr_sorted[-10:]
        rest_tr = tr_sorted[:-10]
        strat40 = [rest_tr[int(round(k * (len(rest_tr) - 1) / 39))] for k in range(40)]

        gc.collect()
        tp1 = time.perf_counter()
        _, pk1 = encode_chunk_list(model, top10, q_chunks, pad_id, mspec["pooling"], mspec["token_budget"], mspec["max_bs"], hidden_size)
        if r_chunks is not None:
            _, pk1b = encode_chunk_list(model, top10, r_chunks, pad_id, mspec["pooling"], mspec["token_budget"], mspec["max_bs"], hidden_size)
            pk1 = max(pk1, pk1b)
        dt_top10 = time.perf_counter() - tp1

        tp2 = time.perf_counter()
        _, pk2 = encode_chunk_list(model, strat40, q_chunks, pad_id, mspec["pooling"], mspec["token_budget"], mspec["max_bs"], hidden_size)
        if r_chunks is not None:
            _, pk2b = encode_chunk_list(model, strat40, r_chunks, pad_id, mspec["pooling"], mspec["token_budget"], mspec["max_bs"], hidden_size)
            pk2 = max(pk2, pk2b)
        dt_strat40 = time.perf_counter() - tp2

        pilot_peak_mb = max(pk1, pk2, get_ram_mb()[1])
        # Ước tính toàn bộ 3.865 câu: ~11 câu dài nhất toàn bộ + 3.854 câu theo phân bố phân tầng
        projected_s = dt_top10 * (n_items / len(train_indices)) + dt_strat40 * ((n_items - 11) / 40.0)
        pilot_info = {
            "dt_top10_s": round(dt_top10, 2),
            "dt_strat40_s": round(dt_strat40, 2),
            "pilot_50_total_s": round(dt_top10 + dt_strat40, 2),
            "projected_full_s": round(projected_s, 1),
            "projected_full_hours": round(projected_s / 3600.0, 3),
            "pilot_peak_ram_mb": round(pilot_peak_mb, 1),
        }
        print(f"[{cfg_name}] Pilot 50 câu train: {json.dumps(pilot_info, ensure_ascii=False)}", flush=True)

        # Đo luôn thời gian suy luận đơn lẻ (batch=1, 1 luồng CPU) trên 100 câu train phân tầng
        sample100 = [tr_sorted[int(round(k * (len(tr_sorted) - 1) / 99))] for k in range(100)]
        for w_i in sample100[:3]:
            _ = encode_chunk_list(model, [w_i], q_chunks, pad_id, mspec["pooling"], 8192, 1, hidden_size)
        single_lats_ms: list[float] = []
        for s_i in sample100:
            ts0 = time.perf_counter()
            p_s = parsed_list[s_i]
            # Tính kèm tokenize + extract features để phản ánh thời gian suy luận thực mỗi request
            txt_s = (mspec["prefix"] + p_s["full_question"]) if mspec["prefix"] else p_s["full_question"]
            ids_s = tokenizer.encode(txt_s, truncation=False, add_special_tokens=True)
            _ = extract_all_features_from_parsed(p_s, len(ids_s), len(ids_s))
            _ = encode_chunk_list(model, [s_i], q_chunks, pad_id, mspec["pooling"], 8192, 1, hidden_size)
            if r_chunks is not None and r_chunks[s_i]:
                _ = encode_chunk_list(model, [s_i], r_chunks, pad_id, mspec["pooling"], 8192, 1, hidden_size)
            single_lats_ms.append((time.perf_counter() - ts0) * 1000.0)

        lat_arr = np.array(single_lats_ms, dtype=np.float64)
        rss_bench, peak_bench = get_ram_mb()
        bench_1thread = {
            "n_train_samples": 100,
            "threads": 1,
            "p50_ms": round(float(np.percentile(lat_arr, 50)), 2),
            "p95_ms": round(float(np.percentile(lat_arr, 95)), 2),
            "mean_ms": round(float(np.mean(lat_arr)), 2),
            "max_ms": round(float(np.max(lat_arr)), 2),
            "ram_resident_mb": round(rss_bench, 1),
            "ram_peak_mb": round(max(peak_bench, pilot_peak_mb), 1),
        }
        print(f"[{cfg_name}] Suy luận batch=1 (1 luồng, 100 câu train): {json.dumps(bench_1thread)}", flush=True)

    work_lens = [
        sum(len(ch) for ch in q_chunks[i]) + (sum(len(ch) for ch in r_chunks[i]) if r_chunks else 0)
        for i in range(n_items)
    ]

    if pilot_peak_mb > MAX_RAM_GB * 1024:
        reason = f"Pilot 50 câu vượt ngưỡng 6 GB RAM ({pilot_peak_mb:.1f} MB > {MAX_RAM_GB*1024:.0f} MB)"
        skip_p.write_text(
            json.dumps({"cfg": cfg_name, "reason": reason, "pilot_50": pilot_info, "bench_1thread": bench_1thread}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[{cfg_name}] BỎ QUA: {reason}", flush=True)
        return

    # Giới hạn 3 giờ áp dụng cho A4 (BAAI/bge-m3 8.192 token, nặng) theo đúng yêu cầu Vòng A4
    if model_key == "bge_m3" and projected_s > MAX_PROJECTED_SECONDS:
        reason = f"Pilot 50 câu ước tính mất {projected_s/3600:.2f} giờ ({projected_s:.0f}s), vượt giới hạn 3 giờ trên CPU 1 luồng"
        skip_p.write_text(
            json.dumps({"cfg": cfg_name, "reason": reason, "pilot_50": pilot_info, "bench_1thread": bench_1thread}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[{cfg_name}] BỎ QUA: {reason}", flush=True)
        return

    # Encode toàn bộ 3.865 câu với checkpoint
    order_all = sorted(range(n_items), key=lambda i: work_lens[i])
    if ckpt_npy.exists() and ckpt_json.exists():
        emb = np.load(ckpt_npy)
        ck = json.loads(ckpt_json.read_text(encoding="utf-8"))
        done_mask = np.array(ck["done_mask"], dtype=bool)
        prev_elapsed = float(ck.get("encode_s", 0.0))
        peak_all = float(ck.get("peak_ram_mb", bench_1thread["ram_peak_mb"]))
        print(f"[{cfg_name}] Tiếp tục từ checkpoint: {int(done_mask.sum())}/{n_items}", flush=True)
    else:
        emb = np.zeros((n_items, out_dim), dtype=np.float32)
        done_mask = np.zeros(n_items, dtype=bool)
        prev_elapsed = 0.0
        peak_all = float(bench_1thread["ram_peak_mb"])

    remaining = [i for i in order_all if not done_mask[i]]
    blk_size = 160 if mspec["max_length"] > 512 else 320
    t_enc0 = time.perf_counter()

    for s_pos in range(0, len(remaining), blk_size):
        sub = remaining[s_pos : s_pos + blk_size]
        v_q, pk_b = encode_chunk_list(
            model, sub, q_chunks, pad_id, mspec["pooling"], mspec["token_budget"], mspec["max_bs"], hidden_size
        )
        if pk_b > peak_all:
            peak_all = pk_b
        if r_chunks is not None:
            v_r, pk_r = encode_chunk_list(
                model, sub, r_chunks, pad_id, mspec["pooling"], mspec["token_budget"], mspec["max_bs"], hidden_size
            )
            if pk_r > peak_all:
                peak_all = pk_r
            for idx in sub:
                emb[idx] = np.concatenate([v_q[idx], v_r[idx]]).astype(np.float32)
                done_mask[idx] = True
        else:
            for idx in sub:
                emb[idx] = v_q[idx]
                done_mask[idx] = True

        cur_el = prev_elapsed + (time.perf_counter() - t_enc0)
        n_done = int(done_mask.sum())
        np.save(ckpt_npy, emb)
        ckpt_json.write_text(
            json.dumps({"done_mask": done_mask.tolist(), "encode_s": cur_el, "peak_ram_mb": peak_all}),
            encoding="utf-8",
        )
        rate = n_done / max(cur_el, 1e-6)
        eta_m = (n_items - n_done) / max(rate, 1e-6) / 60.0
        print(f"[{cfg_name}] {n_done}/{n_items} ({100*n_done/n_items:.1f}%) | {cur_el:.1f}s | {rate:.2f} câu/s | ETA {eta_m:.1f}p | peak={peak_all:.0f}MB", flush=True)

    t_encode = prev_elapsed + (time.perf_counter() - t_enc0)
    assert emb.shape == (n_items, out_dim)
    assert not np.isnan(emb).any() and not np.isinf(emb).any()
    assert bool(done_mask.all())

    np.save(npy_p, emb)
    if ckpt_npy.exists():
        ckpt_npy.unlink()
    if ckpt_json.exists():
        ckpt_json.unlink()

    meta = {
        "cfg": cfg_name,
        "model_key": model_key,
        "hf_model": mspec["hf_model"],
        "max_length": 128 if b_mode == "B2_128" else mspec["max_length"],
        "prefix": mspec["prefix"],
        "pooling": mspec["pooling"],
        "b_mode": b_mode,
        "shape": list(emb.shape),
        "n_truncated": n_trunc,
        "pct_truncated": round(100.0 * n_trunc / n_items, 2),
        "load_time_s": round(t_load, 2),
        "encode_all_time_s": round(t_encode, 2),
        "pilot_50": pilot_info,
        "bench_1thread": bench_1thread,
        "peak_ram_mb": round(peak_all, 1),
        "created_at": dt.datetime.now(dt.timezone.utc).isoformat(),
    }
    meta_p.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    if skip_p.exists():
        skip_p.unlink()
    done_p.write_text(json.dumps({"cfg": cfg_name, "status": "DONE", "shape": list(emb.shape)}, indent=2), encoding="utf-8")
    print(f"[{cfg_name}] HOÀN TẤT -> {npy_p} ({t_encode:.1f}s, peak={peak_all:.1f} MB)", flush=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--round", choices=["A", "B"], default="A")
    ap.add_argument("--best-model-key", type=str, default=None, help="Cho vòng B: e5_base | e5_small | gte_base | bge_m3")
    ap.add_argument("--only", type=str, default=None, help="Danh sách cfg phân cách dấu phẩy")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--worker", nargs=3, metavar=("CFG", "MODEL_KEY", "B_MODE"), default=None)
    args = ap.parse_args()

    if args.worker:
        cfg_n, m_k, b_m = args.worker
        run_worker(cfg_n, m_k, b_m, force=args.force)
        return

    py_exe = str(ROOT / ".venv" / "Scripts" / "python.exe")
    if args.round == "A":
        specs = list(ROUND_A_SPECS)
    else:
        if not args.best_model_key or args.best_model_key not in MODEL_CATALOG:
            raise SystemExit("Vòng B cần --best-model-key thuộc " + str(list(MODEL_CATALOG)))
        mk = args.best_model_key
        specs = [
            (f"B2_{mk}_headtail", mk, "B2"),
            (f"B3_{mk}_split2", mk, "B3"),
            (f"B4_{mk}_chunk", mk, "B4"),
        ]

    only_set = set(args.only.split(",")) if args.only else None
    for cfg_n, m_k, b_m in specs:
        if only_set and cfg_n not in only_set:
            continue
        cmd = [py_exe, str(Path(__file__).resolve()), "--worker", cfg_n, m_k, b_m]
        if args.force:
            cmd.append("--force")
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
