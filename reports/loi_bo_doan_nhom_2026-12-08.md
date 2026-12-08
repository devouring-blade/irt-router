# Lỗi bộ đoán nhóm v1_retrain: phân loại theo "khuôn đề", không theo nội dung (phát hiện 2026-12-08)

Ghi lại để làm báo cáo: phát hiện thế nào, nguyên nhân, đo được gì, hướng sửa. Bản bị lỗi: `artifacts/predictor/v1_retrain`
(e5-small B1 512 + 52 đặc trưng + LightGBM PCA-64 + isotonic, train 3.560 câu, 12 model).

## 1. Phát hiện
Thử 3 câu người dùng gõ tự nhiên (gửi `{"messages":[{"role":"user","content":...}]}`):

| Câu | Nhóm đúng | Bộ đoán | p(nhóm) |
|---|---|---|---|
| Xin chào, hôm nay thế nào? | Sáng tạo | Sáng tạo | 0,993 |
| Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ. | Suy luận | **Sáng tạo** | 0,990 |
| Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình. | Suy luận | **Sáng tạo** | 0,998 |

Đổi lời (12 biến thể) → cả 12 vẫn Sáng tạo, p(Suy luận) ≤ 0,003.

Sửa câu cho giống khuôn câu train → lật sang Suy luận:

| Câu gửi | Sáng tạo | Suy luận |
|---|---|---|
| Toán gốc | 0,990 | 0,001 |
| Toán gốc + "\n\nChỉ trả lời đáp án cuối, không giải thích." | 0,143 | 0,765 |
| Toán viết LaTeX `$\mathbb{P}$` + đuôi trên | 0,002 | 0,991 |
| Code gốc | 0,998 | 0,000 |
| Code gốc + khối `assert topo_sort(...)` kiểu MBPP | 0,000 | 0,999 |
| Khung HumanEval "Complete the Python function…" + `def topo_sort` | 0,000 | 1,000 |
| Toán gốc + metadata `use_case=calculation` | 0,946 | 0,045 |

## 2. Nguyên nhân (đã đo)
1. **Nhãn nhóm gắn theo nguồn bộ đề, không theo loại việc.** 33/40 nguồn chỉ thuộc 1 nhóm. Suy luận = GSM8K/MATH/HumanEval/MBPP/BIRD/VMLU…: 586/586 câu có khuôn (đuôi "Chỉ trả lời…", A/B/C/D, assert, khung HumanEval, schema SQL); 0 câu hỏi trơn. Sáng tạo = benchmax/WildChat/InfoBench/WritingBench…: chứa cả 41 câu code, 7 câu tính toán, 93 câu kiến thức dạng văn xuôi (train).
2. **Đặc trưng lộ khuôn.** `n_paragraphs = 1`: Suy luận 0%, Sáng tạo 70%. Tách đóng góp (SHAP LightGBM, log-odds Sáng tạo − Suy luận) câu toán gốc: tổng +7,52 = đặc trưng số +4,96 (n_paragraphs +2,40, n_tools +1,37…) + embedding +1,87.
3. **Nhãn nhiễu làm lệch cả embedding.** 10 câu train gần nhất (cosine e5) với câu toán: 7 Suy luận; với câu code: 4 Sáng tạo (code viết mở bị gán Sáng tạo), 4 Hành động, 2 Suy luận. kNN-10 chỉ embedding: đúng nhóm test 86,2%.
4. **Metadata.** LightGBM train không bỏ trống `domain`/`use_case` (chỉ nhánh MLP bỏ 20%); `c4_uc_khong_ro` bị tách 0 lần ở cả 3 model (nhóm, b, a) → request không có metadata là trường hợp chưa từng thấy. Con số "bỏ trống 30% chỉ tăng LL 0,2486→0,2529" trong `docs/phuong_phap.md` đo trên MLP 64, không phải LightGBM.
5. **Đo đánh giá không bắt được lỗi.** Đúng nhóm: train 100%, test 97,7%, 33 câu test từ nguồn chưa thấy 84,8%. 272/305 câu test cùng nguồn với train → cùng khuôn.

## 3. Ảnh hưởng tới router
- Đoán sai nhóm → dùng sai cột θ. Câu toán gốc: P(Haiku) 0,722 khi bị đoán Sáng tạo, 0,844 khi đoán Suy luận (θ Haiku: Sáng tạo 1,56, Suy luận 2,79).
- Ngược chiều với model có θ Suy luận < θ Sáng tạo (qwen 0,82/1,29; flash-lite 1,04/2,09): P bị thổi lên → có thể chọn model yếu cho câu toán.
- b cũng lệch theo khuôn: −0,14 (gốc) → −0,34 (thêm đuôi).
- Isotonic chỉ có 54 mức P khác nhau → P dồn bậc.
- Fit IRT (θ, a/b câu train) không bị ảnh hưởng bởi bộ đoán, nhưng θ theo nhóm bị trộn vì nhóm Sáng tạo chứa cả code/toán/kiến thức.

## 4. Hướng sửa
Xem phần trao đổi 2026-12-08; tóm tắt: tập đo câu tự nhiên từ nguồn có sẵn (không train) → gán lại nhãn theo loại việc + fit lại IRT → làm sạch khuôn dùng chung train/runtime cho phần đoán nhóm → bỏ đặc trưng lộ khuôn, bỏ trống metadata cho LightGBM → thêm bản bỏ khuôn → kiểm chéo theo nguồn → xuất v2, không ghi đè v1_retrain.

Script thử ở `reports/loi_bo_doan_nhom_scripts/`: r6.py (8 biến thể), r7.py (12 câu đổi lời), r8.py (khuôn train), r9.py (SHAP), r10.py (láng giềng embedding), r11.py (kiểm báo cáo agent khác).
