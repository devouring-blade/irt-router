# Kiểm bộ chấm code (2026-12-07)

## 1. Kiểm mù 480 ô (Opus, mỗi loại 40 ô code cho đạt + 20 ô code cho trượt)
Ô lệch được so với kết quả CUỐI trong ma trận (sau khi LLM xét lại các ô trượt).

| Cách chấm | Khớp | Ghi chú |
|---|---|---|
| mcq | 100% | |
| exact_match | 100% | |
| code_tests | 100% | |
| tool_call (bộ cũ) | 100% | |
| sql_exec | 94.7% | 3 ô agent cho sai chỉ là suy đoán (không có DB); code chạy SQL thật nên giữ kết quả code |
| json_schema | 95.0% | 3 ô "đạt nhầm", cả 3 do LLM xét lại lật trượt → đạt |
| ifeval | 80.0% | 10 ô lệch do luật bộ cũ = đúng định dạng VÀ giám khảo ≥7 (đề kiểm bỏ qua nội dung), không phải lỗi code; 2 ô "đạt nhầm" do LLM xét lại lật |
| tool_call (bộ mới) | 80.0% | Lỗi bộ chấm thật, đã sửa (mục 2) |

Kết luận: code KHÔNG chấm đạt nhầm ở mọi loại. Chỗ yếu là bước LLM xét lại ô trượt: trong mẫu 33 ô bị lật thì 5 ô Opus không đồng ý (json 3/11, ifeval 2/4; exact_match, code, sql đều đồng ý).

## 2. Lỗi bộ chấm tool mới (scripts/gateway/bfcl_grader.py), đã sửa
- no_call: câu trả lời dạng native_tool_v1 luôn có khóa "tool_calls" nên bị coi là "định gọi tool" → trượt oan (~160 ô API).
- Cú pháp gọi hàm Python `f(a="x")` (dạng gốc BFCL, Sol dùng ở bản tiếng Việt) không đọc được → trượt oan.
- Tự kiểm: 941 ca, 0 sai. Ô trượt API: deepseek 72→23, flash-lite 69→29, qwen 61→22.

## 3. Đã áp (scripts/gateway/qa/apply_qa.py)
- Bộ cũ: 15 ô LLM lật nhầm (json 13, ifeval 2) trả về trượt, regrade="qa_flip_revert"; sao lưu matrix.jsonl.bak_before_qa. Ô đạt 23.662 → 23.647.
- Bộ mới: 40 ô tool trượt oan → đạt, ở data/gateway/new_v1/qa_overrides.json; áp khi nạp ma trận mới (chấm tool bằng bfcl_grader đã sửa trước).
- Ca ranh giới giữ nguyên theo agent (không chấm thêm, người dùng chốt dừng).

## 4. Đợt kiểm (đã xong)
- data/gateway/qa/flip_audit: kiểm lại TOÀN BỘ 184 ô LLM đã lật (json_schema 152, ifeval 32).
- data/gateway/qa/tool_recheck: LLM xét 102 ô tool mới code còn trượt (chuẩn BFCL khắt khe: "Healdsburg, CA", đơn vị nhiệt độ...). Phần API tiếng Việt chạy xong thì chạy lại script để thêm lô.
