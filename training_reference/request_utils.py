"""Xử lý văn bản request và trích xuất đặc trưng thống nhất (dùng chung cho train offline và router_service online).

Đảm bảo 100% nhất quán giữa:
  - Dữ liệu chuẩn OpenAI trong data/gateway/v1/requests.jsonl (messages, tools, tool_choice, response_format, metadata)
  - Dữ liệu gọi trực tiếp qua HTTP POST /route (cả kiểu OpenAI messages lẫn kiểu cũ question/tools/choices).
"""
from __future__ import annotations

import json
import math
import re
from typing import Any

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "scripts" / "router" / "predictor") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts" / "router" / "predictor"))

from n_feat_lib import (  # noqa: E402
    detect_vi,
    extract_features_single,
    format_request_text,
)

# Danh mục cố định cho C4 (one-hot domain & use_case; giá trị lạ/thiếu rơi về mặc định)
KNOWN_DOMAINS = [
    "chung",
    "ky_thuat",
    "tai_chinh_ngan_hang",
    "noi_bo_chung",
    "phap_ly",
    "y_te",
    "o_to",
    "bat_dong_san",
]
KNOWN_USE_CASES = [
    "khong_ro",
    "knowledge_qa",
    "rag_qa",
    "agent_tool",
    "drafting",
    "extraction",
    "calculation",
    "translation",
    "coding",
    "summarization",
    "chat",
    "text_to_sql",
    "ticket_triage",
]

# Danh sách cột chuẩn của v1 (31 đặc trưng gốc)
V1_31_COLS = [
    "req_n_chars",
    "log_n_chars",
    "log_n_tokens",
    "log_q_n_tokens",
    "frac_over_512",
    "over_512",
    "n_words",
    "n_tools",
    "tools_json_chars",
    "n_tool_params_total",
    "n_tool_params_max",
    "n_tool_required_params_total",
    "has_choices",
    "n_choices",
    "choices_chars",
    "lang_vi_detect",
    "vi_diacritic_ratio",
    "n_lines",
    "n_paragraphs",
    "longest_block_chars",
    "first_para_chars",
    "n_code_fences",
    "has_code",
    "n_latex",
    "digit_ratio",
    "upper_ratio",
    "punct_ratio",
    "n_urls",
    "n_json_braces",
    "n_question_marks",
    "n_bullets",
]

V1_LOG1P_COLS = {
    "choices_chars",
    "first_para_chars",
    "longest_block_chars",
    "n_bullets",
    "n_choices",
    "n_code_fences",
    "n_json_braces",
    "n_latex",
    "n_lines",
    "n_paragraphs",
    "n_question_marks",
    "n_tool_params_max",
    "n_tool_params_total",
    "n_tool_required_params_total",
    "n_urls",
    "n_words",
    "req_n_chars",
    "tools_json_chars",
    # C1-C3 count features that also need log1p
    "c1_schema_max_depth",
    "c1_nested_params",
    "c1_enum_params",
    "c2_n_numbers",
    "c2_n_math_ops",
    "c2_n_table_rows",
    "c2_n_questions",
    "c3_n_constraints",
}

C1_COLS = [
    "c1_params_mean",
    "c1_req_ratio",
    "c1_schema_max_depth",
    "c1_nested_params",
    "c1_enum_params",
    "c1_tool_choice_forced",
    "c1_tool_choice_none",
]

C2_COLS = [
    "c2_n_numbers",
    "c2_number_token_ratio",
    "c2_has_inline_code",
    "c2_has_math_formula",
    "c2_n_math_ops",
    "c2_has_table",
    "c2_n_table_rows",
    "c2_n_questions",
]

C3_COLS = [
    "c3_n_constraints",
    "c3_has_length_constraint",
    "c3_has_negative_constraint",
    "c3_has_case_constraint",
    "c3_has_format_constraint",
    "c3_has_json_req",
]

C4_COLS = [f"c4_dom_{d}" for d in KNOWN_DOMAINS] + [f"c4_uc_{u}" for u in KNOWN_USE_CASES]

C5_COLS = [
    "c5_knn_b_mean",
    "c5_knn_b_wmean",
    "c5_knn_b_std",
    "c5_knn_a_mean",
    "c5_knn_loga_mean",
    "c5_knn_sim_mean",
    "c5_knn_sim_max",
    "c5_knn_grp_0",
    "c5_knn_grp_1",
    "c5_knn_grp_2",
    "c5_knn_grp_3",
    "c5_knn_grp_4",
    "c5_knn_grp_5",
]

# Regex patterns cho B3, C2, C3
_RE_Q_TAIL = re.compile(
    r"(?im)^(?:câu hỏi|hỏi|question|yêu cầu|nhiệm vụ|task|query)\s*[:：]"
)
_RE_DOC_HEAD = re.compile(
    r"(?im)^(?:tài liệu|văn bản|đoạn văn|ngữ cảnh|bối cảnh|document|passage|context|article|text)\s*[:：]"
)
_RE_NUMBER = re.compile(r"(?<!\w)[+-]?\d+(?:[.,]\d+)*(?!\w)")
_RE_INLINE_CODE = re.compile(r"`[^`\n]{1,120}`")
_RE_MATH_OPS = re.compile(r"[=<>≤≥≠±×÷∑∏∫√^]|\\[a-zA-Z]{2,}")
_RE_TABLE_SEP = re.compile(r"(?m)^\s*\|?(?:\s*:?-{2,}:?\s*\|)+\s*:?-{2,}:?\s*\|?\s*$")
_RE_TABLE_PIPE = re.compile(r"(?m)^\s*\|.+\|.+\|\s*$")
_RE_QUESTION_SENT = re.compile(
    r"\?|(?:(?<=\s)|^)(?:hãy cho biết|cho biết|là gì|như thế nào|bao nhiêu|ở đâu|khi nào|tại sao|vì sao|"
    r"có phải không|đúng hay sai|what is|how many|how much|why does|which of the following)\b",
    re.IGNORECASE,
)

_RE_C3_LEN = re.compile(
    r"\b(?:ít nhất|tối thiểu|không quá|tối đa|nhiều nhất|không dưới|không vượt quá|đúng\s+\d+|chính xác\s+\d+|"
    r"dưới\s+\d+\s*(?:từ|câu|dòng|ký tự|đoạn)|trên\s+\d+\s*(?:từ|câu|dòng|ký tự|đoạn)|"
    r"at least\s+\d+|at most\s+\d+|no more than\s+\d+|less than\s+\d+\s*(?:words|sentences|lines|characters|paragraphs)|"
    r"more than\s+\d+\s*(?:words|sentences|lines|characters|paragraphs)|exactly\s+\d+\s*(?:words|sentences|bullet|paragraphs|items))\b",
    re.IGNORECASE,
)
_RE_C3_NEG = re.compile(
    r"\b(?:không dùng|không được dùng|không sử dụng|không được phép|cấm dùng|tránh dùng|không nhắc đến|không nói|"
    r"không thêm lời|chỉ trả lời|chỉ in ra|"
    r"do not use|don't use|without using|never use|avoid using|do not include|don't include|do not mention|only output)\b",
    re.IGNORECASE,
)
_RE_C3_CASE = re.compile(
    r"\b(?:viết hoa|in hoa|chữ hoa|viết thường|chữ thường|"
    r"all caps|uppercase|capital letters|lowercase|all lowercase)\b",
    re.IGNORECASE,
)
_RE_C3_FMT = re.compile(
    r"\b(?:định dạng|theo mẫu|theo cấu trúc|bắt đầu bằng|kết thúc bằng|lặp lại chính xác|dấu ngoặc kép|gạch đầu dòng|"
    r"markdown|yaml|xml|csv|html|"
    r"format as|formatted as|start with|end with|repeat the|double quotes|bullet points|postscript|p\.s\.)\b",
    re.IGNORECASE,
)
_RE_C3_JSON = re.compile(
    r"\b(?:json|json_schema|schema)\b|```json",
    re.IGNORECASE,
)


def _content_to_str(c: Any) -> str:
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for p in c:
            if isinstance(p, dict):
                if p.get("type") == "text" or "text" in p:
                    parts.append(str(p.get("text") or ""))
            elif p is not None:
                parts.append(str(p))
        return "\n".join(parts)
    return "" if c is None else str(c)


def format_tools_brief(tools: list | None) -> str:
    if not tools:
        return ""
    t_lines = []
    for t in tools:
        fn = t.get("function", t) if isinstance(t, dict) else {}
        if isinstance(fn, dict):
            name = str(fn.get("name") or "").strip()
            desc = " ".join(str(fn.get("description") or "").split())
            if name and desc:
                t_lines.append(f"{name}: {desc}")
            elif name:
                t_lines.append(name)
    return ("Tools: " + " | ".join(t_lines)) if t_lines else ""


def parse_request_parts(raw_req: dict[str, Any]) -> dict[str, Any]:
    """Trích các thành phần chuẩn từ một bản ghi (hoặc payload HTTP POST /route).

    Hỗ trợ cả:
      - Bản ghi trong requests.jsonl: có khóa 'request' chứa {messages, tools, ...} và tùy chọn 'meta'.
      - Payload trực tiếp kiểu OpenAI: {messages, tools, tool_choice, response_format, metadata, stream, model}
      - Payload kiểu v1 cũ: {question, tools, choices, system, metadata, ...}
    """
    if "request" in raw_req and isinstance(raw_req["request"], dict) and (
        "messages" in raw_req["request"] or "question" in raw_req["request"]
    ):
        inner = raw_req["request"]
        meta = raw_req.get("meta") or inner.get("metadata") or {}
    else:
        inner = raw_req
        meta = raw_req.get("metadata") or raw_req.get("meta") or {}

    msgs = inner.get("messages")
    system_parts: list[str] = []
    prior_parts: list[str] = []
    last_user = ""

    if isinstance(msgs, list) and msgs:
        non_sys: list[tuple[str, str]] = []
        for m in msgs:
            if not isinstance(m, dict):
                continue
            role = str(m.get("role") or "user").lower()
            txt = _content_to_str(m.get("content")).strip()
            if role == "system":
                if txt:
                    system_parts.append(txt)
            else:
                non_sys.append((role, txt))
        if non_sys:
            u_indices = [i for i, (r, t) in enumerate(non_sys) if r == "user" and t]
            idx = u_indices[-1] if u_indices else (len(non_sys) - 1)
            last_user = non_sys[idx][1]
            for r, t in non_sys[:idx]:
                if t:
                    prior_parts.append(f"{r}: {t}")
    else:
        if inner.get("system"):
            system_parts.append(str(inner["system"]).strip())
        last_user = str(inner.get("question") or "").strip()

    system_text = "\n".join(system_parts).strip()
    prior_text = "\n".join(prior_parts).strip()

    # question tổng hợp dùng cho 31 đặc trưng v1 & B1/B2/B4
    q_blocks = [b for b in (system_text, prior_text, last_user) if b]
    full_question = "\n\n".join(q_blocks)

    tools = inner.get("tools")
    if tools is not None and not isinstance(tools, list):
        tools = None
    choices = inner.get("choices")
    if choices is not None and not isinstance(choices, list):
        choices = None

    tool_choice = inner.get("tool_choice")
    response_format = inner.get("response_format")
    stream = bool(inner.get("stream", meta.get("stream", False)))
    req_model = inner.get("model", "auto")

    # Tách cho B3: câu hỏi cuối của user vs phần còn lại (tài liệu, system, tools)
    user_q_only, doc_in_user = _split_user_question_and_doc(last_user)
    tools_str = format_tools_brief(tools)
    choices_str = ""
    if choices:
        extra_c = [str(c).strip() for c in choices if str(c).strip() and str(c).strip() not in full_question]
        if extra_c:
            choices_str = "Choices: " + " | ".join(extra_c)
    rest_blocks = [b for b in (system_text, prior_text, doc_in_user, tools_str, choices_str) if b]
    rest_text = "\n\n".join(rest_blocks)

    domain = meta.get("domain")
    use_case = meta.get("use_case")

    return {
        "model": req_model,
        "full_question": full_question,
        "last_user": last_user,
        "user_q_only": user_q_only,
        "rest_text": rest_text,
        "system_text": system_text,
        "prior_text": prior_text,
        "tools": tools,
        "choices": choices,
        "tool_choice": tool_choice,
        "response_format": response_format,
        "stream": stream,
        "domain": str(domain).strip() if domain else "chung",
        "use_case": str(use_case).strip() if use_case else "khong_ro",
        "meta": meta,
    }


def _split_user_question_and_doc(last_user: str) -> tuple[str, str]:
    """Tách câu hỏi/lệnh chính của user và tài liệu đính kèm (nếu có) phục vụ Vòng B3."""
    s = (last_user or "").strip()
    if len(s) <= 350:
        return s, ""

    # 1. Nếu có đánh dấu 'Câu hỏi:' / 'Question:' ở phần sau của văn bản
    matches_q = list(_RE_Q_TAIL.finditer(s))
    if matches_q and matches_q[-1].start() > 120:
        pos = matches_q[-1].start()
        return s[pos:].strip(), s[:pos].strip()

    # 2. Nếu có đánh dấu 'Tài liệu:' / 'Document:' sau phần hướng dẫn đầu
    m_doc = _RE_DOC_HEAD.search(s)
    if m_doc and 15 <= m_doc.start() <= 600:
        instr = s[: m_doc.start()].strip()
        doc_body = s[m_doc.start() :].strip()
        return instr, doc_body

    # 3. Văn bản rất dài nhiều đoạn: lấy đoạn ngắn cuối (hoặc đoạn đầu nếu cuối là code/schema) làm câu hỏi
    paras = [p.strip() for p in re.split(r"\n\s*\n+", s) if p.strip()]
    if len(paras) >= 3 and len(s) > 700:
        if paras[-1].startswith("```") or paras[-1].startswith("{"):
            return paras[0], "\n\n".join(paras[1:])
        if len(paras[-1]) <= 500:
            return paras[-1], "\n\n".join(paras[:-1])

    return s, ""


def _schema_depth(obj: Any, cur: int = 0) -> int:
    if isinstance(obj, dict):
        if not obj:
            return cur
        # Chỉ tính độ sâu cấu trúc properties / items / anyOf / oneOf / allOf
        depths = [cur]
        if "properties" in obj and isinstance(obj["properties"], dict):
            for v in obj["properties"].values():
                depths.append(_schema_depth(v, cur + 1))
        if "items" in obj:
            depths.append(_schema_depth(obj["items"], cur + 1))
        for k in ("anyOf", "oneOf", "allOf"):
            if k in obj and isinstance(obj[k], list):
                for v in obj[k]:
                    depths.append(_schema_depth(v, cur + 1))
        return max(depths)
    if isinstance(obj, list):
        return max((_schema_depth(x, cur) for x in obj), default=cur)
    return cur


def _count_nested_and_enum(props: Any) -> tuple[int, int]:
    if not isinstance(props, dict):
        return 0, 0
    nested = 0
    enums = 0
    for v in props.values():
        if not isinstance(v, dict):
            continue
        t = v.get("type")
        if t in ("object", "array") or (isinstance(t, list) and any(x in ("object", "array") for x in t)):
            nested += 1
        if "enum" in v:
            enums += 1
        if "properties" in v:
            n2, e2 = _count_nested_and_enum(v["properties"])
            nested += n2
            enums += e2
        if isinstance(v.get("items"), dict) and "properties" in v["items"]:
            n2, e2 = _count_nested_and_enum(v["items"]["properties"])
            nested += n2
            enums += e2
    return nested, enums


def extract_all_features_from_parsed(
    parsed: dict[str, Any],
    n_tokens_full: int,
    n_tokens_q: int,
) -> dict[str, float]:
    """Tính toàn bộ 31 đặc trưng v1 + C1 + C2 + C3 + C4 cho một request đã parse."""
    q = parsed["full_question"]
    tools = parsed["tools"]
    choices = parsed["choices"]

    base = extract_features_single(
        question=q,
        tools=tools,
        choices=choices,
        language=None,
        n_tokens_full=n_tokens_full,
        n_tokens_q=n_tokens_q,
    )
    out: dict[str, float] = {k: float(base[k]) for k in V1_31_COLS}

    # --- C1: cấu trúc tools ---
    n_tools = int(base["n_tools"])
    tot_p = int(base["n_tool_params_total"])
    tot_req = int(base["n_tool_required_params_total"])
    max_depth = 0
    nested_p = 0
    enum_p = 0
    if tools:
        for t in tools:
            fn = t.get("function", t) if isinstance(t, dict) else {}
            params = fn.get("parameters") if isinstance(fn, dict) else None
            if isinstance(params, dict):
                max_depth = max(max_depth, _schema_depth(params, 1))
                np_i, ep_i = _count_nested_and_enum(params.get("properties"))
                nested_p += np_i
                enum_p += ep_i
    tc = parsed["tool_choice"]
    tc_forced = 0
    tc_none = 0
    if isinstance(tc, dict) or (isinstance(tc, str) and tc.lower() in ("required", "any")):
        tc_forced = 1
    elif isinstance(tc, str) and tc.lower() == "none":
        tc_none = 1

    out["c1_params_mean"] = float(tot_p / n_tools) if n_tools > 0 else 0.0
    out["c1_req_ratio"] = float(tot_req / tot_p) if tot_p > 0 else 0.0
    out["c1_schema_max_depth"] = float(max_depth)
    out["c1_nested_params"] = float(nested_p)
    out["c1_enum_params"] = float(enum_p)
    out["c1_tool_choice_forced"] = float(tc_forced)
    out["c1_tool_choice_none"] = float(tc_none)

    # --- C2: dấu hiệu nội dung ---
    n_words = max(int(base["n_words"]), 1)
    n_nums = len(_RE_NUMBER.findall(q))
    has_inline = 1.0 if _RE_INLINE_CODE.search(q) is not None else 0.0
    n_math_ops = len(_RE_MATH_OPS.findall(q))
    has_math = 1.0 if (base["n_latex"] > 0 or n_math_ops >= 3) else 0.0
    pipe_rows = len(_RE_TABLE_PIPE.findall(q))
    tab_rows = sum(1 for ln in q.splitlines() if ln.count("\t") >= 2)
    n_tbl_rows = pipe_rows + tab_rows
    has_tbl = 1.0 if (_RE_TABLE_SEP.search(q) is not None or pipe_rows >= 2 or tab_rows >= 2) else 0.0
    n_qs = len(_RE_QUESTION_SENT.findall(q))

    out["c2_n_numbers"] = float(n_nums)
    out["c2_number_token_ratio"] = float(min(n_nums / n_words, 1.0))
    out["c2_has_inline_code"] = has_inline
    out["c2_has_math_formula"] = has_math
    out["c2_n_math_ops"] = float(n_math_ops)
    out["c2_has_table"] = has_tbl
    out["c2_n_table_rows"] = float(n_tbl_rows)
    out["c2_n_questions"] = float(n_qs)

    # --- C3: ràng buộc đề ---
    c_len = len(_RE_C3_LEN.findall(q))
    c_neg = len(_RE_C3_NEG.findall(q))
    c_case = len(_RE_C3_CASE.findall(q))
    c_fmt = len(_RE_C3_FMT.findall(q))
    rf = parsed["response_format"]
    rf_json = isinstance(rf, dict) and str(rf.get("type", "")).lower() in ("json_object", "json_schema")
    has_json = 1.0 if (rf_json or _RE_C3_JSON.search(q) is not None) else 0.0

    out["c3_n_constraints"] = float(c_len + c_neg + c_case + c_fmt)
    out["c3_has_length_constraint"] = 1.0 if c_len > 0 else 0.0
    out["c3_has_negative_constraint"] = 1.0 if c_neg > 0 else 0.0
    out["c3_has_case_constraint"] = 1.0 if c_case > 0 else 0.0
    out["c3_has_format_constraint"] = 1.0 if c_fmt > 0 else 0.0
    out["c3_has_json_req"] = has_json

    # --- C4: one-hot meta.domain & meta.use_case ---
    dom = parsed["domain"] if parsed["domain"] in KNOWN_DOMAINS else "chung"
    uc = parsed["use_case"] if parsed["use_case"] in KNOWN_USE_CASES else "khong_ro"
    for d in KNOWN_DOMAINS:
        out[f"c4_dom_{d}"] = 1.0 if dom == d else 0.0
    for u in KNOWN_USE_CASES:
        out[f"c4_uc_{u}"] = 1.0 if uc == u else 0.0

    return out


def transform_feature_matrix(raw_mat: Any, col_names: list[str]) -> Any:
    """Áp log1p cho các cột đếm dương trước khi chuẩn hóa z-score."""
    import numpy as np

    mat = np.array(raw_mat, dtype=np.float64, copy=True)
    for j, c in enumerate(col_names):
        if c in V1_LOG1P_COLS:
            mat[:, j] = np.log1p(np.maximum(mat[:, j], 0.0))
    return mat.astype(np.float32)
