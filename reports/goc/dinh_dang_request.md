# Định dạng request chuẩn của gateway (bản nháp v0, chờ duyệt)

Ngày: 2026-12-07. Căn cứ: đề AIP-01 (gateway nhận request từ ứng dụng nội bộ, có tool, schema, RAG, ticket).

## 1. Nguyên tắc
1. **Request giữ đúng dạng ứng dụng gửi qua dây**: thân request chuẩn OpenAI Chat Completions (LiteLLM dùng chuẩn này). Router chỉ được đọc phần `request` và `meta.app_id`.
2. **Tách 4 phần**: `request` (thứ gateway nhận), `meta` (thông tin gateway biết hoặc tự tính), `eval` (đáp án và cách chấm, router không được thấy), `provenance` (nguồn gốc, độ thật).
3. **Ghi rõ độ thật của từng bản ghi** (`provenance.realism`). Không trộn dữ liệu thật và dữ liệu tổng hợp mà không đánh dấu.
4. Tài liệu RAG, ticket, kết quả tool **nằm trong `messages`** như ứng dụng thật gửi. `meta` chỉ ghi số liệu thống kê về chúng.

## 2. Cấu trúc bản ghi
```json
{
  "id": "req_000123",
  "split": "train",

  "request": {
    "model": "auto",
    "messages": [
      {"role": "system", "content": "<system prompt của ứng dụng>"},
      {"role": "user", "content": "<lượt trước, nếu có>"},
      {"role": "assistant", "content": "<lượt trước, nếu có>"},
      {"role": "user", "content": "<câu hỏi kèm tài liệu RAG / ticket>"}
    ],
    "tools": null,
    "tool_choice": null,
    "response_format": null,
    "max_tokens": null,
    "temperature": null
  },

  "meta": {
    "app_id": "cskh_oto",
    "domain": "o_to",
    "use_case": "ticket_triage",
    "language": "vi",
    "n_turns": 1,
    "n_tools": 0,
    "has_schema": false,
    "n_context_docs": 2,
    "context_tokens": 1450,
    "prompt_tokens": 1720,
    "pii": ["phone", "name"]
  },

  "eval": {
    "grading": "llm_judge",
    "answer": "<đáp án chuẩn hoặc null>",
    "choices": null,
    "tests": null,
    "rubric": null,
    "expected_tool_calls": null,
    "output_schema": null
  },

  "provenance": {
    "source": "csconda",
    "source_id": "…",
    "group_id": "…",
    "realism": "wrapped",
    "lang_origin": "vi",
    "irt_operation": "Đọc",
    "irt_subtype": "rag"
  }
}
```

## 3. Giá trị chuẩn
| Trường | Giá trị |
|---|---|
| `meta.domain` | `bat_dong_san`, `o_to`, `y_te`, `tai_chinh_ngan_hang`, `phap_ly`, `noi_bo_chung` (nhân sự, IT, văn phòng), `ky_thuat` (code, SQL), `chung` |
| `meta.use_case` | `rag_qa`, `extraction` (trả JSON), `ticket_triage` (phân loại / định tuyến ticket), `ticket_reply`, `summarization`, `agent_tool` (gọi tool), `text_to_sql`, `coding`, `drafting` (soạn văn bản công việc), `translation`, `chat` (trợ lý / CSKH), `knowledge_qa`, `calculation` |
| `provenance.realism` | `native`: request thật thu được, giữ nguyên. `wrapped`: nội dung thật (câu hỏi người dùng, tài liệu, ticket) được đặt vào khung ứng dụng (system prompt, tools). `synthetic`: nội dung do nguồn tự tổng hợp hoặc dịch máy. |
| `meta.pii` | danh sách loại PII có trong request (`name`, `phone`, `email`, `id_number`, `address`, `medical`, `account`), để kiểm tra phần che PII |

## 4. Ánh xạ dữ liệu hiện có (3.705 câu)
| Dạng hiện tại | Số câu | `use_case` | `realism` | Việc cần làm |
|---|---|---|---|---|
| Có tools (xlam_vi, vi_fc_test, complexfunc, when2call) | 514 | `agent_tool` | synthetic | Đã đúng dạng; thêm system prompt ứng dụng |
| JSON schema (liquid_extract) | 319 | `extraction` | synthetic | Chuyển schema sang `response_format` |
| SQL (bird_mini_dev) | 55 | `text_to_sql` | wrapped | Schema DB vào system |
| Kèm tài liệu (xlsum, ent_rag, viquad2, vifinbench, alqac, csconda…) | 794 | `rag_qa` / `summarization` / `ticket_triage` | wrapped / synthetic | Tách tài liệu khỏi câu hỏi theo khuôn RAG |
| Trắc nghiệm đề thi (villm_eval, vigetext, vmlu…) | 648 | `knowledge_qa` | synthetic | Không giống traffic thật → giảm tỷ trọng hoặc chỉ dùng làm câu mốc |
| Bài tập ngắn (simpleqa, toán, code) | 389 | `knowledge_qa` / `calculation` / `coding` | synthetic | Giữ một phần |
| Chat / viết / dịch | 986 | `chat` / `drafting` / `translation` | wildchat: native; còn lại synthetic | Giữ |

## 5. Điểm cần người dùng quyết
1. **System prompt lấy ở đâu.** Theo CLAUDE.md không được tự viết câu hỏi. Có 2 cách:
   a) Lấy system prompt thật từ nguồn công khai (bộ sưu tập system prompt mở, mẫu ứng dụng của LiteLLM/LangChain).
   b) Viết tay khoảng 10–15 khung ứng dụng (mỗi `app_id` một khung), đánh dấu `wrapped`. Câu hỏi và tài liệu vẫn lấy từ nguồn.
2. **Hội thoại nhiều lượt** (CLAUDE.md ghi "chưa làm"): đưa vào ngay hay để sau? Định dạng trên đã hỗ trợ sẵn.
3. **648 câu trắc nghiệm đề thi**: giữ nguyên, giảm tỷ trọng, hay chỉ dùng làm câu mốc IRT?
4. **Tỷ lệ mục tiêu theo `use_case`**: theo request mẫu của bên tổ chức (nếu xin được) hay tự đặt tạm?
