# Dữ liệu

## 1. Tổng quan

| | |
|---|---|
| Số request | 3.865 (train 3.560, test 305) |
| Ngôn ngữ | tiếng Việt 2.676, tiếng Anh 1.189; nhiều nội dung có cả hai bản, chung `group_id` và luôn cùng split |
| Số model | 12 |
| Số ô (model × câu) có câu trả lời thật, đã chấm | 35.423 |
| Nhóm hành vi | Đọc 906, Sáng tạo 724, Hành động 615, Suy luận 586, Biến đổi 543, Kiến thức 491 |
| Cách chấm | llm_judge 1.266, mcq 728, tool_call 615, exact_match 589, json_schema 318, ifeval 221, code_tests 81, sql_exec 47 |
| File | `data/benchmark/requests.jsonl` (16 MB) |

Dữ liệu được xây cho bài toán gateway doanh nghiệp (đề AIP-01: y tế, ô tô, bất động sản): request giữ **đúng dạng ứng dụng gửi qua dây** (OpenAI Chat Completions, có `tools`, `response_format`, tài liệu RAG nằm trong `messages`), kèm `meta` (domain, use_case, ngôn ngữ, số token…) và `eval` (đáp án, cách chấm) mà router không được thấy.

## 2. Định dạng một bản ghi

```json
{
  "id": "doc_0656", "split": "train",
  "request": {"model": "auto", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "Tài liệu: ... Câu hỏi: ..."}],
              "tools": null, "response_format": null},
  "meta": {"app_id": "cskh_oto", "domain": "o_to", "use_case": "rag_qa", "language": "vi", "n_tools": 0, "has_schema": false, "prompt_tokens": 1720},
  "eval": {"grading": "llm_judge", "answer": "...", "choices": null, "tests": null, "expected_tool_calls": null, "output_schema": null},
  "provenance": {"source": "...", "source_id": "...", "group_id": "...", "lang_origin": "vi", "irt_operation": "Đọc", "irt_subtype": "rag", "batch": "old_v1"}
}
```

Đặc tả đầy đủ: [`reports/goc/dinh_dang_request.md`](../reports/goc/dinh_dang_request.md). Trong mã nguồn, `graders.flatten_record` chuyển bản ghi này về dạng phẳng cho bộ chấm.

## 3. Nguồn

Câu hỏi lấy từ bộ công khai rồi bọc thành request doanh nghiệp (thêm system prompt, tài liệu, tool), dịch sang ngôn ngữ còn lại bằng LLM mạnh và rà soát lại; một phần là dữ liệu soạn theo kịch bản ứng dụng (CSKH ô tô, trích xuất bất động sản, đọc báo cáo tài chính, luật Việt Nam). Mỗi bản ghi ghi `provenance.source`. Các nguồn chính theo nhóm:

| Nhóm | Nguồn tiêu biểu |
|---|---|
| Biến đổi | bộ trích xuất JSON theo schema tự soạn, PhoMT / FLORES (dịch), Dolly, SAMSum, VietNews (tóm tắt) |
| Hành động | Berkeley Function-Calling Leaderboard (BFCL live, parallel, nested, no_call), ComplexFuncBench |
| Kiến thức | VMLU, ViLLM-Eval, ALQAC (luật), SimpleQA, câu hỏi sản phẩm ngân hàng |
| Suy luận | GSM8K/MATH/AIME, GPQA, JEEBench, FinQA/DocFinQA, MBPP, HumanEval, BIRD mini-dev (SQL) |
| Sáng tạo | IFEval (ràng buộc), WritingPrompts, Arena-Hard, WildChat tiếng Việt, kịch bản role-play |
| Đọc | RAGBench, TechQA, CUAD (hợp đồng), PubMedQA, Banking77 (phân loại), báo cáo tài chính và luật Việt Nam |

## 4. Ma trận câu × model và cách điền ô

- 5 model rẻ (Haiku, Qwen, Flash-Lite, Luna, DeepSeek) trả lời **mọi** câu.
- 7 model mạnh chỉ trả lời tập 1.996 câu train mà có model rẻ trượt, cộng toàn bộ 305 câu test. Lý do: tiền; câu mà cả 5 model rẻ đều đúng thì model mạnh đúng 99,7 % (kiểm trên 4.602 ô thật).
- **Khi fit IRT**, ô "câu dễ × model mạnh" còn thiếu được điền là đạt (9.384 ô), chỉ trong bộ nhớ. **Khi đánh giá** chỉ dùng ô thật; test 305 câu có đủ 12 × 305 ô thật.
- Chia fold cho bộ đoán: X = 1.987 câu train đủ 12 ô thật, chia 5 bộ cân bằng theo nhóm × ngôn ngữ × dễ/khó, giữ `group_id`; Y = 1.573 câu còn lại chỉ dùng để train, không bao giờ đánh giá. `data/benchmark/folds_x.json`.

## 5. Chấm và kiểm chất lượng chấm

Xem [`bo_cham.md`](bo_cham.md). Tóm tắt kiểm mù 480 ô bằng Opus ([`reports/goc/kiem_bo_cham.md`](../reports/goc/kiem_bo_cham.md)): mcq, exact_match, code_tests, tool_call cũ khớp 100 %; sql_exec 94,7 % (lệch do agent không có DB); json_schema 95 %; chỗ yếu là bước LLM xét lại ô trượt, đã rà toàn bộ 184 ô bị lật.

## 6. File dữ liệu trong project

| File | Dùng cho |
|---|---|
| `data/benchmark/requests.jsonl` | Request, đáp án, cách chấm của 3.865 câu |
| `data/benchmark/cell_cost_latency.npz` | Đúng/sai, tiền, độ trễ thật của 12 × 305 ô test |
| `data/benchmark/test_P_12.npz` | P của bộ đoán cho 12 model trên test (kiểm parity) |
| `data/benchmark/test_item_params.npz` | (a, b, p_group) của 305 câu test |
| `data/benchmark/folds_x.json` | Chia fold đã dùng khi train bộ đoán |
| `data/benchmark/cell_scores.jsonl` | Điểm 0–10 và bậc 0/1/2 của 35.423 ô (12 model × câu): đầu vào của IRT theo điểm v2 |
| `data/benchmark/requests_rewritten.jsonl` | Bản viết lại bỏ dấu vân tay benchmark của 3.865 câu (cùng id). Chỉ phần train được dùng để train v2 |
| `data/bo_phu/` | 480 request tự nhiên để đo bộ đoán nhóm (xem `data/bo_phu/README.md`) |
| `data/anchors/anchor_pool.jsonl` | 3.560 câu train với (a, b, nhóm) đã fit: kho câu mốc để thêm model |
| `data/anchors/anchor_tokens.npz` | Token vào/ra của 4 model API trên từng câu: ước tính chi phí trước khi chạy |
| `artifacts/predictor/v2/irt_grm_params.json` (= `v2/irt_params.json`) | IRT theo điểm GRM 3 bậc: a, b, nhóm, cách chấm của 3.560 câu train; θ 12 model; ngưỡng d (xem [v2.md](v2.md)) |
| `artifacts/predictor/v1_retrain/irt_params.json` | a, b, nhóm của 3.560 câu train; θ của 12 model |
| `artifacts/predictor/v1_retrain/irt_fit_analysis.json` | CV 10-fold, bootstrap, so với bản fit cũ |
| `artifacts/predictor/v1_retrain/predictor_chosen.json` | Cấu hình bộ đoán được chọn và lý do |

Không có trong repo: 6 file SQLite của BIRD (581 MB) cho `sql_exec`, câu trả lời nguyên văn của 35.423 ô (chỉ có đúng/sai và tiền).

## 7. Giấy phép

Mỗi nguồn giữ giấy phép riêng (MIT, Apache-2.0, CC BY, CC BY-SA, một số chỉ cho nghiên cứu như ViGEText, HLE cần đồng ý điều khoản). Dữ liệu trong repo dùng cho nghiên cứu và đánh giá; kiểm tra giấy phép từng nguồn trước khi dùng thương mại.
