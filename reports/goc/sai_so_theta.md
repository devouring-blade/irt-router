# Sai số của θ trong IRT: tính từ đâu, và đọc thế nào

Áp dụng cho bản fit chính ngày 2026-12-06 (`run_irt_fit.py --impute-easy`, `data/router/irt_params.json`).

## 1. Mô hình
- P(đúng) = sigmoid(a_i · (θ[m, g] − b_i)), trong đó θ[m, g] = θ_chung[m] + δ[m, g].
  - g là nhóm hành vi: Đọc, Biến đổi, Kiến thức, Suy luận, Sáng tạo, Hành động.
  - a_i là độ phân biệt riêng của từng câu; b_i là độ khó.
- Tiên nghiệm (`prior`): θ ~ N(0, 1), δ ~ N(0, 0,5), log a ~ N(0, 0,5), b ~ N(0, 2).
- Có hai đại lượng "θ chung", **không phải cùng một thứ**:
  - `theta[m]["chung"]`: tham số θ_chung trong mô hình.
  - Trung bình θ của 6 nhóm. Cao hơn θ_chung khoảng 0,05–0,16, vì δ trung bình dương ở các model mạnh.

## 2. 11 model trong fit chính: bootstrap theo câu
- Cách làm (`irt_fit.bootstrap`): lấy mẫu có hoàn lại **3.407 câu train** (giữ mọi ô của câu được chọn), fit lại toàn bộ mô hình,
  lặp **B = 100** lần (seed 42). Sai số là độ lệch chuẩn của 100 lần ước lượng; khoảng tin cậy 95% lấy phân vị 2,5–97,5%.
- Bootstrap theo câu đưa vào cả độ bất định của a, b, vì câu thay đổi giữa các lần.
- Trường `bootstrap_se[m]["mean_6g_se"]` là **sai số của trung bình θ 6 nhóm**, không phải của θ_chung.
  Sai số theo nhóm: `bootstrap_se[m][<nhóm>]`.

| Model | θ_chung | TB 6 nhóm | Sai số (TB 6 nhóm) | KTC 95% (TB 6 nhóm) |
|---|---:|---:|---:|---|
| Carbon | 3,88 | 4,04 | 0,094 | 3,90 – 4,21 |
| Neon | 3,87 | 4,03 | 0,092 | 3,83 – 4,19 |
| Opus | 3,85 | 4,01 | 0,092 | 3,83 – 4,20 |
| Sol | 3,63 | 3,78 | 0,097 | 3,62 – 3,99 |
| Hydrogen | 3,54 | 3,68 | 0,102 | 3,53 – 3,91 |
| Sonnet | 3,22 | 3,35 | 0,101 | 3,15 – 3,54 |
| luna | 2,37 | 2,47 | 0,068 | 2,35 – 2,63 |
| deepseek | 2,16 | 2,25 | 0,061 | 2,13 – 2,35 |
| Haiku | 1,95 | 2,03 | 0,066 | 1,92 – 2,19 |
| flash-lite | 1,67 | 1,74 | 0,063 | 1,63 – 1,85 |
| qwen | 1,00 | 1,04 | 0,053 | 0,93 – 1,12 |

**Đính chính:** trong bảng gửi người dùng lúc trước, cột θ chung là θ_chung nhưng sai số đi kèm là sai số của TB 6 nhóm.
Hai đại lượng lệch nhau khoảng 0,1. Khi báo cáo, phải dùng cặp **TB 6 nhóm ± sai số** (bảng trên), hoặc ghi rõ θ_chung không có sai số bootstrap.

## 3. Astra: xấp xỉ Laplace, không phải bootstrap
- Astra không nằm trong fit chính. θ của Astra được ước lượng riêng bằng `fit_new_model`, với a, b **cố định** lấy từ fit chính.
- Sai số = căn bậc hai đường chéo của nghịch đảo ma trận Hessian của hậu nghiệm tại điểm cực đại (xấp xỉ Laplace).
  θ_chung = 3,59 ± 0,23; TB 6 nhóm = 3,74.
- Sai số này **không tính độ bất định của a, b**, nên không so trực tiếp được với sai số bootstrap của 11 model. Nếu cần so, nên bootstrap Astra theo câu.

## 4. Lưu ý do có ô điền câu dễ
- Bootstrap lấy mẫu cả 12.416 ô điền (pass = True). Khi đó các ô điền được coi như dữ liệu quan sát chắc chắn.
- Sai số của model mạnh vì vậy có thể **thấp hơn thực tế**: giả định "model mạnh đúng câu dễ" có độ bất định khoảng 0,5–1%, mà bootstrap không phản ánh.
- Tương tự, chỉ số CV (log-loss 0,204, AUC 0,920) cao hơn một phần nhờ các ô điền dễ đoán. Bản không điền: 0,285 / 0,879.
