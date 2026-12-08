# Thiết kế: IRT theo điểm từng ô + bộ đoán bỏ dấu vân tay (bản nháp 2026-12-08, chờ duyệt)

Giữ nguyên: 3.865 câu, 12 model, ma trận `data/gateway/v1/matrix.jsonl` (có nguyên văn câu trả lời), split train 3.560 / test 305, 5-fold trên 1.987 câu X (Y luôn ở train), seed 42, test chạy 1 lần.

## Phần 1. Ra điểm cho mỗi ô

### 1.1 Chốt 2026-12-08: chỉ dùng điểm có sẵn, KHÔNG cờ lỗi chết, KHÔNG chấm lại
| Cách chấm | Điểm ô | Nguồn |
|---|---|---|
| llm_judge, ifeval | judge_score 0–10 có sẵn | matrix.jsonl |
| mcq, exact_match, sql_exec | 0 hoặc 10 (đúng/sai) | có sẵn |
| code_tests, json_schema, tool_call | tỉ lệ test/trường/tham số đúng × 10 (tính lại từ `response`, chạy máy, không tốn API); chưa tính được thì 0/10 | matrix.jsonl |
Chia bậc từ điểm: 0–4 → 0, 5–6 → 1, 7–8 → 2, 9–10 → 3 (chốt sau khi xem phân bố).

## Phần 2. Dùng điểm

### 2.1 Mô hình: Graded Response Model nhiều chiều, ngưỡng dùng chung
P(Y_im ≥ k) = σ(a_i · (θ_m,g(i) − b_i − d_t,k)), k = 1..K
- θ_m,g: năng lực model m ở nhóm g (như cũ).
- a_i: độ phân biệt câu i; b_i: độ khó câu i (như cũ, giữ ý nghĩa).
- d_t,k: khoảng cách giữa các bậc, **dùng chung theo cách chấm t** (d_t,1 < d_t,2 < d_t,3). Câu chỉ có 0/3 (mcq, exact) rút về 2PL cũ.
- Lợi: bộ đoán vẫn chỉ đoán (nhóm, a, b) như cũ; d_t,k lấy theo loại câu.
- Ô câu dễ model mạnh không làm: trước đây điền "đạt"; nay điền bậc 3 chỉ khi 5 model yếu đều bậc 3, còn lại để trống (MAR).

### 2.2 Router: người dùng chọn mức cần, không phải ngưỡng chấm
Chọn model rẻ nhất có P(Y ≥ k*) ≥ τ.
| Chế độ | k* | Nghĩa |
|---|---|---|
| Siêu tiết kiệm / tiết kiệm | 1 | Chỉ cần không hỏng |
| Cân bằng / đảm bảo | 2 | Đạt |
| Đảm bảo cao | 3 | Tốt |
τ giữ như 5 chế độ hiện có, chỉnh lại sau khi fit.

### 2.3 Đánh giá (giữ khung cũ)
- Cùng 5-fold trên 1.987 câu X; chỉ số: log-loss theo bậc + RPS (ranked probability score); so với 2PL cũ ở mức k* = "đạt".
- Test 305 chạy 1 lần.

## Phần 3. Bộ đoán: agent bỏ dấu vân tay
- Agent viết lại **phần lời yêu cầu** của mỗi câu train thành kiểu người dùng gõ: bỏ đuôi "Chỉ trả lời…", bỏ A/B/C/D (đưa phương án vào câu nếu cần), bỏ khung HumanEval/MBPP, bỏ LaTeX thừa. **Không sửa** tài liệu đính kèm, `tools`, schema SQL (code ghép lại nguyên văn).
- Giữ nhóm, a, b, group_id, fold của câu gốc. Lưu bản viết lại ở file riêng; không ghi đè `requests.jsonl`.
- Lưu ý: CLAUDE.md quy tắc 1 chỉ cho LLM dịch/lọc/chấm → viết lại lời yêu cầu là ngoại lệ do người dùng đề xuất (2026-12-08), ghi vào báo cáo.
- Train bộ phân loại nhóm trên bản viết lại (có thể trộn bản gốc); bộ đoán b, a giữ bản gốc (khuôn "chỉ trả lời đáp án" ảnh hưởng độ khó thật).
- Đặc trưng: tính trên bản viết lại → đặc trưng lộ khuôn (n_paragraphs, n_lines) tự mất tác dụng, đặc trưng thật (n_tools, tools_json_chars, có tài liệu dài) giữ nguyên. Nghiên cứu riêng: so phân bố từng đặc trưng gốc vs viết lại + bỏ từng đặc trưng trên OOF.
- Bỏ trống `use_case`/`domain` 20% khi train LightGBM.
- Xuất `artifacts/predictor/v2`, giữ `v1_retrain`.
