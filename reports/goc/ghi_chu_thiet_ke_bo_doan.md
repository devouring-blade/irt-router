# Ghi chú: bộ đoán (nhóm, b, a) của router

Ngày ghi: 2026-12-06. Làm **sau khi** chốt dữ liệu và fit lại IRT.

## Đặc trưng thêm bên cạnh embedding (giúp đoán a, b tốt hơn)
Lý do: embedding e5 cắt ở 512 token, mất phần sau của tài liệu dài và danh sách tools dài, trong khi độ dài và số tools liên quan trực tiếp đến độ khó b.

- Số token của request (toàn bộ, không cắt)
- Số tools trong tham số `tools`
- Có tài liệu kèm hay không, và độ dài tài liệu
- Ngôn ngữ (vi / en)
- Có system prompt hay không, và độ dài system prompt

## Embedding
- **Chốt so 3 model** (người dùng, 2026-12-06), cùng 5-fold:
  1. `intfloat/multilingual-e5-base` (512 token; đã có `scripts/router/embed_items.py`, chưa chạy)
  2. `Alibaba-NLP/gte-multilingual-base` (8.192 token)
  3. `BAAI/bge-m3` (8.192 token, nặng hơn ~2–3 lần)
- Tiêu chí chọn: đoán P tốt hơn **và** độ trễ mỗi request chấp nhận được cho hạ tầng.
- Trước khi chạy cả bộ: đo thử 50 câu trên máy để ước lượng thời gian.

## Đầu ra sau embedding (ĐÃ DUYỆT 2026-12-06)
- Đầu vào: embedding + đặc trưng ở trên (token lấy log, chuẩn hóa).
- Thân chung: MLP 1 lớp ẩn (~256, dropout) → 3 đầu:
  - `nhóm`: 6 logit → softmax → p(g)
  - `b`: 1 số
  - `log a`: 1 số → a = exp(log a) > 0
- θ[model, nhóm] giữ cố định từ IRT (fit trên train) → thêm model mới vẫn chỉ cần θ, không train lại.
- P(model m đúng) = Σ_g p(g) · sigmoid(a·(θ[m,g] − b)) (trộn mềm theo xác suất nhóm, không chốt cứng 1 nhóm).
- Loss: BCE trên ô ma trận (k/n) + CE nhãn nhóm (phụ) + phạt nhẹ lệch khỏi a, b đã fit (tùy chọn).
- Baseline so sánh: 2 bước rời (phân loại nhóm + hồi quy ridge b, log a), và bản tuyến tính thay MLP.

## Cách train
- Nhãn a, b: lấy từ IRT fit **chỉ trên câu train** (không để rò 300 câu test).
- Ưu tiên train thẳng trên đúng/sai (bộ đoán ra a, b → tính P → so với ma trận), thay vì hồi quy theo con số a, b đã fit, vì a, b fit từ khoảng 12 model có nhiễu.
- 5-fold theo `group_id`; test 300 câu chạy một lần cuối.
