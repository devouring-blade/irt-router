# Báo cáo Fit IRT 2PL Đa Chiều (Bản cuối — Sau hiệu chỉnh chéo hãng toàn bộ Gemini 4 & `set_23`)

- **Ngày tạo**: 2026-12-06
- **Script / thư viện**: Dùng lại trực tiếp `scripts/router/irt_fit.py` (`fit_irt`, `fit_new_model`, `predict`, `bootstrap`), điều phối bởi `scripts/router/run_irt_fit.py`, `seed = 42`.
- **File tham số đã lưu**: `data/router/irt_params.json` (`a_mode = "item"`). Các phiên bản trước được lưu giữ tại `data/router/irt_params.v1.json` / `.v2.json` / `.v3.json` và `reports/router/irt_fit_report.v1.md` / `.v2.md` / `.v3.md`.
- **Dữ liệu đầu vào**: `data/router/matrix.jsonl` + `data/router/matrix_manual.jsonl` (mỗi ô `(model, item_id)` lấy dòng mới nhất). So với v2, toàn bộ các thay đổi gồm:
  1. **Hiệu chỉnh giám khảo `chat-gemini-4-carbon`** (`set_09_sonnet` + `set_13_sonnet` → `claude-sonnet-5-5`, 573 ô, đã ghi nhận ở v3): 51 đạt → trượt, 1 trượt → đạt (trên `train+val`: -44 ô ròng).
  2. **Hiệu chỉnh giám khảo `chat-gemini-4-hydrogen`** (`set_10_sonnet` + `set_14_sonnet` → `claude-sonnet-5-5`, 567 ô): 54 đạt → trượt, 3 trượt → đạt (trên `train+val`: 49 đạt → trượt, 3 trượt → đạt, giảm ròng **-46 ô**; trên `test`: 5 đạt → trượt).
  3. **Nhập `set_23`** (`jscores_001.jsonl` → `claude-sonnet-5-5`, 17/19 ô Google tự chấm còn sót): `matrix.jsonl` cập nhật 5 ô của `gemini-3.1-flash-lite` (1 ô đổi `True → False`: `sangtao_2104`, `train`, `8.0 → 6.0`; 4 ô giữ `True`), `matrix_manual.jsonl` cập nhật 12 ô (`neon` 4, `carbon` 4, `hydrogen` 4 — đều giữ `True`). Giữ nguyên điểm cũ cho 2 ô `sangtao_0517` thiếu trong bản rút gọn (`chat-gemini-4-carbon`, `chat-gemini-4-hydrogen`).
  - Dùng: `pass ∈ {True, False}` (1/0); `"truncated_max_tokens"` (8 ô) và `"refused_content_filter"` (4 ô) tính là **trượt (0)**.
  - Bỏ (thiếu / không dùng): `"call_error"` (1 ô), `"excluded_single_turn"` (593 ô `complexfunc` của các model chat), các câu trong `data/irt/excluded_items.json` (**56 câu**: 54 câu trong `train+val`, 2 câu trong `test`), và `claude-haiku-5-5` (API thử cũ 300 câu). Hiện có **0 ô `pending_judge`** và **0 ô `pending_sandbox`**.
  - Thiếu dữ liệu theo thiết kế chạy vòng (MAR): **không điền giả**.
- **Tách tập**:
  - **Fit chính (`train + val`)**: **25.318 ô**, **3.407 câu** (3.168 `train` + 239 `val` sau khi trừ 54 câu bị loại), **11 model**.
  - **Tập `test` (giữ riêng tuyệt đối, KHÔNG dùng khi fit hay CV)**: **2.375 ô**, **298 câu** (300 câu gốc trừ 2 câu trong `excluded_items.json`).
  - **Model mới (`chat-gpt-6.2-astra`)**: **KHÔNG đưa vào fit chính**; chỉ ước lượng $\theta$ bằng `fit_new_model` với $a, b$ cố định trên **404 ô** `train+val` hợp lệ (so với **332 ô** chỉ từ 377 câu mốc; 38 ô `test` của Astra không dùng).

---

## 1. Kiểm tra chéo (`a_mode="item"` vs `a_mode="subtype"`) và Calibration

Thiết lập kiểm tra chéo (`seed = 42`): xáo ngẫu nhiên toàn bộ 25.318 ô `train+val` và chia **10-fold CV** (mỗi fold giấu ngẫu nhiên 10% ô ≈ 2.532 ô để đo log-loss, AUC, Brier và calibration trên ô bị giấu; Fold 0 là một lần giấu ngẫu nhiên 10% ô). Kèm hai mốc tham chiếu: `baseline` (tỉ lệ đúng theo cặp `model × nhóm`) và `fixed` (Rasch, $a_i = 1$).

### 1.1 Kết quả kiểm tra chéo (Bản cuối)

| Mô hình | Fold 0 (10% giấu) Log-loss | Fold 0 AUC | 10-fold Pooled Log-loss | 10-fold Mean ± SD Log-loss | 10-fold Pooled AUC | 10-fold Mean ± SD AUC | Brier (10-fold) | ECE (10-fold) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (`model × nhóm`) | 0,4010 | 0,6979 | 0,4097 | 0,4097 ± 0,0082 | 0,6947 | 0,6960 ± 0,0143 | 0,1266 | 0,0041 |
| `fixed` (Rasch, $a=1$) | 0,2837 | 0,8783 | 0,2916 | 0,2916 ± 0,0113 | 0,8713 | 0,8713 ± 0,0128 | 0,0861 | 0,0105 |
| **`item` ($a_i$ riêng từng câu)** | **0,2812** | **0,8813** | **0,2886** | **0,2886 ± 0,0119** | **0,8761** | **0,8760 ± 0,0128** | **0,0854** | **0,0046** |
| `subtype` ($a$ chung theo loại con) | 0,3335 | 0,8642 | 0,3496 | 0,3496 ± 0,0184 | 0,8599 | 0,8596 ± 0,0134 | 0,0897 | 0,0464 |

**Lựa chọn**: **`a_mode = "item"`** thắng tuyệt đối `a_mode = "subtype"` trên **10/10 fold** (log-loss thấp hơn **0,0610**: `0,2886` vs `0,3496`; AUC cao hơn **+0,0162**: `0,8761` vs `0,8599`; ECE thấp hơn **10 lần**: `0,0046` vs `0,0464`) và vượt `fixed` ($a=1$) ở mọi chỉ số. Với `subtype`, 27 biến $\log a_s$ không đủ lực phạt prior so với 25.318 hạng tử likelihood, khiến $a_{\text{subtype}}$ bị phóng đại vào `[3,67; 21,41]` gây overconfidence nặng.

### 1.2 Độ khớp xác suất (Calibration) trên ô bị giấu (`a_mode="item"`)

| Khoảng $P$ dự đoán | Số ô (10-fold) | $P$ dự đoán TB | Tỉ lệ đúng thực tế | Chênh lệch ($P_{\text{pred}} - P_{\text{obs}}$) | Fold 0 (10%) $n$ | Fold 0 $P_{\text{pred}}$ | Fold 0 $P_{\text{obs}}$ |
|---|---:|---:|---:|---:|---:|---:|---:|
| `[0.0, 0.1)` | 546 | 0,0492 | 0,0989 | -0,0497 | 51 | 0,0454 | 0,1176 |
| `[0.1, 0.2)` | 458 | 0,1481 | 0,1769 | -0,0288 | 43 | 0,1504 | 0,1395 |
| `[0.2, 0.3)` | 458 | 0,2523 | 0,2489 | +0,0034 | 57 | 0,2562 | 0,3333 |
| `[0.3, 0.4)` | 513 | 0,3482 | 0,3119 | +0,0363 | 42 | 0,3567 | 0,3095 |
| `[0.4, 0.5)` | 608 | 0,4526 | 0,4507 | +0,0019 | 55 | 0,4494 | 0,4545 |
| `[0.5, 0.6)` | 783 | 0,5510 | 0,5453 | +0,0056 | 82 | 0,5484 | 0,4878 |
| `[0.6, 0.7)` | 999 | 0,6523 | 0,6316 | +0,0207 | 101 | 0,6517 | 0,6436 |
| `[0.7, 0.8)` | 1.162 | 0,7547 | 0,7453 | +0,0094 | 135 | 0,7579 | 0,7481 |
| `[0.8, 0.9)` | 4.398 | 0,8596 | 0,8620 | -0,0024 | 423 | 0,8601 | 0,8842 |
| `[0.9, 1.0]` | 15.393 | 0,9638 | 0,9633 | +0,0005 | 1.543 | 0,9647 | 0,9637 |
| **Tổng / ECE** | **25.318** | — | — | **ECE = 0,0046** | **2.532** | — | **ECE = 0,0117** |

- Sau khi chấm chéo hãng đầy đủ cả 3 model Gemini 4, **ECE đạt mức tốt nhất từ trước tới nay: `0,0046`** (giảm từ `0,0067` ở v2 và `0,0063` ở v3; Fold 0 giảm từ `0,0170` xuống `0,0117`). Vùng quyết định trọng yếu `[0.8, 1.0]` (chiếm **78,2%** tổng số ô) gần như trùng khít thực nghiệm (`-0,0024` và `+0,0005`).

---

## 2. Năng lực $\theta$ theo model × 6 nhóm và Xếp hạng (Bản cuối)

Ước lượng điểm trên toàn bộ 25.318 ô `train+val` (`a_mode="item"`), sai số chuẩn **SE** từ **bootstrap theo câu hỏi ($B = 100$, `seed = 42`)**.

### 2.1 Bảng $\theta$ (ước lượng ± SE bootstrap) — 11 model chính

Thứ tự xếp hạng theo `mean_6g` (trung bình $\theta$ trên 6 nhóm) **trùng khớp 100%** với thứ tự theo $\theta_{\text{chung}}$.

| Hạng | Model | Số ô (`train+val`) | Tỉ lệ đạt thô | $\theta_{\text{chung}}$ | TB 6 nhóm ± SE (CI 95%) | Biến đổi | Hành động | Kiến thức | Suy luận | Sáng tạo | Đọc |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | `chat-gemini-4-carbon` | 1.561 | 89,6% | +3,737 | **+3,89 ± 0,11** `[3,67; 4,12]` | +4,18 ± 0,24 | +3,23 ± 0,22 | **+3,54 ± 0,18** | **+4,47 ± 0,19** | +3,89 ± 0,19 | **+4,05 ± 0,20** |
| 2 | `chat-gemini-4-neon` | 1.561 | 89,2% | +3,722 | **+3,88 ± 0,11** `[3,69; 4,09]` | **+4,38 ± 0,21** | +3,50 ± 0,22 | +3,31 ± 0,17 | +4,47 ± 0,19 | +3,78 ± 0,22 | +3,83 ± 0,20 |
| 3 | `chat-gpt-6.2-sol` | 1.561 | 87,9% | +3,451 | **+3,60 ± 0,10** `[3,41; 3,79]` | +4,25 ± 0,20 | +2,68 ± 0,22 | +3,01 ± 0,17 | +3,64 ± 0,18 | **+4,12 ± 0,21** | +3,86 ± 0,23 |
| 4 | `chat-claude-opus-5-5` | 532 | 83,3% | +3,450 | **+3,59 ± 0,15** `[3,35; 3,90]` | +3,95 ± 0,30 | +3,39 ± 0,32 | +3,33 ± 0,19 | +3,71 ± 0,29 | +3,48 ± 0,22 | +3,70 ± 0,22 |
| 5 | `chat-gemini-4-hydrogen` | 1.561 | 86,8% | +3,430 | **+3,57 ± 0,10** `[3,38; 3,75]` | +4,00 ± 0,20 | **+3,55 ± 0,20** | +3,16 ± 0,17 | +4,02 ± 0,19 | +2,80 ± 0,15 | +3,91 ± 0,21 |
| 6 | `chat-claude-sonnet-5-5` | 1.585 | 85,3% | +3,188 | **+3,32 ± 0,10** `[3,16; 3,52]` | +3,83 ± 0,20 | +3,51 ± 0,27 | +2,53 ± 0,17 | +3,81 ± 0,21 | +3,01 ± 0,17 | +3,23 ± 0,22 |
| 7 | `gpt-5.6-luna` | 3.407 | 86,8% | +2,347 | **+2,44 ± 0,07** `[2,31; 2,59]` | +3,27 ± 0,16 | +1,65 ± 0,12 | +2,02 ± 0,13 | +2,27 ± 0,14 | +2,57 ± 0,14 | +2,88 ± 0,15 |
| 8 | `deepseek-v4-flash` | 3.406 | 85,4% | +2,139 | **+2,23 ± 0,07** `[2,10; 2,37]` | +2,11 ± 0,13 | +1,38 ± 0,13 | +1,86 ± 0,14 | +3,13 ± 0,15 | +2,69 ± 0,14 | +2,20 ± 0,16 |
| 9 | `chat-claude-haiku-5-5` | 3.330 | 84,0% | +2,035 | **+2,12 ± 0,07** `[2,01; 2,26]` | +3,20 ± 0,17 | +2,58 ± 0,19 | +1,09 ± 0,14 | +2,41 ± 0,15 | +1,14 ± 0,12 | +2,30 ± 0,18 |
| 10 | `gemini-3.1-flash-lite` | 3.407 | 80,2% | +1,660 | **+1,73 ± 0,07** `[1,59; 1,87]` | +2,67 ± 0,14 | +0,49 ± 0,13 | +1,64 ± 0,15 | +0,85 ± 0,10 | +1,73 ± 0,12 | +3,00 ± 0,15 |
| 11 | `qwen-flash` | 3.407 | 73,9% | +1,017 | **+1,06 ± 0,05** `[0,96; 1,14]` | +1,13 ± 0,11 | +0,73 ± 0,12 | +0,87 ± 0,12 | +0,64 ± 0,10 | +1,15 ± 0,11 | +1,83 ± 0,13 |

*(Ghi chú: ở nhóm `Suy luận`, `chat-gemini-4-carbon` = `+4,473` và `chat-gemini-4-neon` = `+4,470`, hòa ở vị trí #1–#2; tổng thể `#3 Sol` `+3,451` và `#4 Opus` `+3,450` chênh chỉ `0,001`.)*

### 2.2 Xếp hạng theo từng nhóm (Bản cuối)

| Nhóm | Top 1 | Top 2 | Top 3 | Hạng 4–6 | Hạng 7–11 (tầng rẻ/trung) |
|---|---|---|---|---|---|
| **Biến đổi** | **Neon (+4,38)** | Sol (+4,25) | Carbon (+4,18) | Hydrogen (+4,00) > Opus (+3,95) > Sonnet (+3,83) | Luna (+3,27) > Haiku (+3,20) > Flash-Lite (+2,67) > DeepSeek (+2,11) > Qwen (+1,13) |
| **Hành động** | **Hydrogen (+3,55)** | Sonnet (+3,51) | Neon (+3,50) | Opus (+3,39) > Carbon (+3,23) > Sol (+2,68) | Haiku (+2,58) > Luna (+1,65) > DeepSeek (+1,38) > Qwen (+0,73) > Flash-Lite (+0,49) |
| **Kiến thức** | **Carbon (+3,54)** | Opus (+3,33) | Neon (+3,31) | Hydrogen (+3,16) > Sol (+3,01) > Sonnet (+2,53) | Luna (+2,02) > DeepSeek (+1,86) > Flash-Lite (+1,64) > Haiku (+1,09) > Qwen (+0,87) |
| **Suy luận** | **Carbon (+4,47)** | Neon (+4,47) | Hydrogen (+4,02) | Sonnet (+3,81) > Opus (+3,71) > Sol (+3,64) | DeepSeek (+3,13) > Haiku (+2,41) > Luna (+2,27) > Flash-Lite (+0,85) > Qwen (+0,64) |
| **Sáng tạo** | **Sol (+4,12)** | Carbon (+3,89) | Neon (+3,78) | Opus (+3,48) > Sonnet (+3,01) > Hydrogen (+2,80) | DeepSeek (+2,69) > Luna (+2,57) > Flash-Lite (+1,73) > Qwen (+1,15) > Haiku (+1,14) |
| **Đọc** | **Carbon (+4,05)** | Hydrogen (+3,91) | Sol (+3,86) | Neon (+3,83) > Opus (+3,70) > Sonnet (+3,23) | Flash-Lite (+3,00) > Luna (+2,88) > Haiku (+2,30) > DeepSeek (+2,20) > Qwen (+1,83) |

---

## 3. Kịch bản "Model mới": `chat-gpt-6.2-astra` (`fit_new_model`)

Cố định $a_i, b_i$ từ mô hình 11 model chính trên `train+val`, chạy `irt_fit.fit_new_model`:
- **Tập chỉ câu mốc (332 ô `train+val`)**: 307 đạt / 25 trượt (**92,5%**).
- **Tập đầy đủ đã làm (404 ô `train+val`)**: 342 đạt / 62 trượt (**84,7%**); 0 ô `pending_judge` còn lại.

| Nhóm | Astra (332 mốc) $\theta \pm \text{SD}$ | CI 95% (chỉ mốc) | Đạt/Tổng (mốc) | Astra (404 mốc+khó) $\theta \pm \text{SD}$ | CI 95% (đầy đủ) | Đạt/Tổng (đầy đủ) | Chênh $\Delta\theta$ (full − mốc) | Giảm SD |
|---|---:|---|---:|---:|---|---:|---:|---:|
| **$\theta_{\text{chung}}$** | **+3,178 ± 0,301** | `[+2,59; +3,77]` | 307/332 | **+3,181 ± 0,268** | `[+2,66; +3,71]` | 342/404 | +0,003 | -11,0% |
| *TB 6 nhóm* | *+3,310* | — | — | *+3,314* | — | — | *+0,004* | — |
| Biến đổi | +3,361 ± 0,475 | `[+2,43; +4,29]` | 58/60 | +3,335 ± 0,454 | `[+2,44; +4,23]` | 58/61 | -0,026 | -4,3% |
| Hành động | +2,641 ± 0,413 | `[+1,83; +3,45]` | 31/38 | +2,754 ± 0,389 | `[+1,99; +3,52]` | 33/41 | +0,113 | -5,9% |
| **Kiến thức** | **+2,934 ± 0,343** | `[+2,26; +3,61]` | 49/59 | **+2,836 ± 0,199** | `[+2,45; +3,23]` | 69/106 | -0,098 | **-42,0%** |
| Suy luận | +3,502 ± 0,389 | `[+2,74; +4,26]` | 53/57 | +3,493 ± 0,351 | `[+2,81; +4,18]` | 54/60 | -0,009 | -9,7% |
| **Sáng tạo** | **+3,705 ± 0,431** | `[+2,86; +4,55]` | 59/60 | **+3,800 ± 0,324** | `[+3,16; +4,44]` | 65/70 | +0,095 | **-24,6%** |
| Đọc | +3,718 ± 0,464 | `[+2,81; +4,63]` | 57/58 | +3,664 ± 0,415 | `[+2,85; +4,48]` | 63/66 | -0,055 | -10,6% |

- **Nhận xét**: `chat-gpt-6.2-astra` (`+3,181 / +3,314`) nằm sát ngay cạnh `#6 chat-claude-sonnet-5-5` (`+3,188 / +3,320`), nổi bật ở `Sáng tạo` (`+3,800`, ngang tầm `#2–#3` giữa `Carbon` `+3,89` và `Neon` `+3,78`, vượt xa `Hydrogen` `+2,80`) và `Đọc` (`+3,664`), trong khi `Kiến thức` (`+2,836`) và `Hành động` (`+2,754`) thấp hơn nhóm đầu.

---

## 4. Phân bố tham số $b$, $a$ và các câu cực trị (Bản cuối)

### 4.1 Tổng quan toàn bộ 3.407 câu (`train+val`)

- **Độ khó $b$**: mean = `-0,035`, SD = `1,354`, min = `-1,316`, P10 = `-1,135`, P25 = `-1,058`, median = `-0,696`, P75 = `+0,776`, P90 = `+2,058`, max = `+4,860`.
- **Độ phân biệt $a$**: mean = `1,148`, SD = `0,156`, min = `0,495`, P10 = `0,950`, P25 = `1,135`, median = `1,166`, P75 = `1,186`, P90 = `1,256`, max = `1,838`.
- **Số câu $a$ thấp**:
  - `a < 0,30`: **0 câu**
  - `a < 0,50`: **1 câu** (`suyluan_0661`, `a = 0,495`, `b = +0,711`) — giữ nguyên từ v2/v3.
  - `a < 0,60`: **17 câu** (v2: 11, v3: 13) | `a < 0,70`: **57 câu** (v2: 45, v3: 56) | `a < 0,80`: **125 câu** (v2: 113, v3: 123).
- **Độ ổn định $a, b$**:
  - So với v2: $r(b_{\text{v2}}, b_{\text{cuối}}) = 0{,}9979$ (`MAD = 0,0238`), $r(a_{\text{v2}}, a_{\text{cuối}}) = 0{,}9769$ (`MAD = 0,0079`).
  - So với v3: $r(b_{\text{v3}}, b_{\text{cuối}}) = 0{,}9991$ (`MAD = 0,0143`), $r(a_{\text{v3}}, a_{\text{cuối}}) = 0{,}9902$ (`MAD = 0,0043`).

### 4.2 Phân bố $b$ và $a$ theo 6 nhóm

| Nhóm | Số câu | $b$ mean | $b$ median | $b$ SD | $b$ `[min; max]` | $a$ mean | $a$ median | $a$ `[min; max]` |
|---|---:|---:|---:|---:|---|---:|---:|---|
| Biến đổi | 615 | -0,18 | -0,80 | 1,00 | `[-0,83; +4,86]` | 1,118 | 1,135 | `[0,555; 1,492]` |
| Hành động | 466 | +0,12 | -0,12 | 1,59 | `[-1,32; +4,19]` | 1,172 | 1,192 | `[0,623; 1,684]` |
| Kiến thức | 592 | +0,10 | -1,13 | 1,76 | `[-1,18; +4,55]` | 1,211 | 1,186 | `[0,536; 1,838]` |
| Suy luận | 546 | -0,10 | -1,13 | 1,32 | `[-1,15; +4,32]` | 1,163 | 1,166 | `[0,495; 1,597]` |
| Sáng tạo | 617 | -0,00 | -1,01 | 1,25 | `[-1,06; +4,42]` | 1,122 | 1,168 | `[0,539; 1,762]` |
| Đọc | 571 | -0,13 | -0,70 | 1,07 | `[-0,76; +4,63]` | 1,107 | 1,136 | `[0,612; 1,557]` |

### 4.3 Phân bố $b$ và $a$ theo 27 loại con (`subtype`)

| Nhóm | Loại con | $n$ | $b$ mean | $b$ median | $b$ SD | $a$ mean | $a$ min |
|---|---|---:|---:|---:|---:|---:|---:|
| Biến đổi | `structured` | 294 | +0,08 | -0,80 | 1,16 | 1,121 | 0,555 |
| Biến đổi | `summarization` | 160 | -0,32 | -0,80 | 0,81 | 1,107 | 0,597 |
| Biến đổi | `translation` | 161 | -0,50 | -0,80 | 0,70 | 1,126 | 0,611 |
| Hành động | `nested` (`complexfunc`) | 76 | **+1,99** | **+2,66** | 1,07 | 1,159 | 0,796 |
| Hành động | `no_call` | 73 | +0,69 | +0,78 | 1,10 | 1,300 | 0,807 |
| Hành động | `single_many` | 113 | +0,01 | -1,29 | 1,74 | 1,107 | 0,623 |
| Hành động | `parallel` | 142 | -0,71 | -1,29 | 1,04 | 1,166 | 0,668 |
| Hành động | `single_few` | 62 | -0,75 | -1,29 | 1,10 | 1,171 | 0,746 |
| Kiến thức | `general` | 208 | +0,81 | +0,34 | 2,00 | 1,246 | 0,566 |
| Kiến thức | `social` | 160 | +0,43 | -0,14 | 1,88 | 1,224 | 0,594 |
| Kiến thức | `law` | 108 | -0,73 | -1,13 | 0,87 | 1,170 | 0,731 |
| Kiến thức | `medicine` | 116 | -0,82 | -1,13 | 0,82 | 1,169 | 0,536 |
| Suy luận | `sql` | 54 | **+1,71** | **+1,83** | 1,09 | 1,085 | 0,518 |
| Suy luận | `finance_calculation` | 80 | +0,47 | +0,24 | 1,10 | 1,281 | 0,816 |
| Suy luận | `math` | 158 | -0,33 | -1,13 | 1,25 | 1,176 | 0,685 |
| Suy luận | `science_calculation` | 181 | -0,40 | -1,13 | 1,18 | 1,137 | 0,495 |
| Suy luận | `coding` | 73 | -0,80 | -1,13 | 0,73 | 1,129 | 0,571 |
| Sáng tạo | `literature` | 122 | +0,23 | +0,26 | 1,40 | 1,141 | 0,655 |
| Sáng tạo | `work_writing` | 121 | +0,03 | -1,01 | 1,41 | 1,105 | 0,539 |
| Sáng tạo | `constraints` | 231 | -0,03 | -0,15 | 1,14 | 1,127 | 0,627 |
| Sáng tạo | `marketing` | 91 | -0,06 | -1,01 | 1,25 | 1,113 | 0,681 |
| Sáng tạo | `conversation` | 52 | -0,40 | -1,01 | 0,89 | 1,104 | 0,602 |
| Đọc | `extraction` | 88 | +0,59 | +0,55 | 1,46 | 1,103 | 0,612 |
| Đọc | `classification` | 79 | +0,08 | -0,70 | 1,35 | 1,075 | 0,632 |
| Đọc | `rag` | 229 | -0,28 | -0,70 | 0,76 | 1,107 | 0,622 |
| Đọc | `finance_reading` | 88 | -0,29 | -0,70 | 0,96 | 1,121 | 0,720 |
| Đọc | `legal_reading` | 87 | -0,49 | -0,70 | 0,74 | 1,126 | 0,701 |

### 4.4 Câu cực trị

| Loại cực trị | Tổng số câu | Theo số model quan sát ($n_{\text{obs}}$) | Theo nhóm |
|---|---:|---|---|
| **Mọi model quan sát đều ĐẠT** | **1.988** (58,4%) | `n=5`: 1.746; `n=11`: **196** (-1 so với v3 do `sangtao_2104` đổi nhãn); `n=6`: 23; `n=10`: 21; `n=4`: 2 | Biến đổi: 413; Đọc: 408; Kiến thức: 348; Sáng tạo: 316; Suy luận: 295; Hành động: 208 |
| **Mọi model quan sát đều TRƯỢT** | **71** (2,1%) | `n=4`: **49** (`complexfunc`); `n=11`: **22** (`Kiến thức`) | Hành động: 49; Kiến thức: 22 |

---

## 5. Bảng phân công giám khảo: Model nào do giám khảo nào chấm

Thống kê trên toàn bộ các ô hợp lệ (`error = None`) có trường `judge` trong `data/router/matrix.jsonl` + `data/router/matrix_manual.jsonl` (tổng **9.982 ô** chấm bằng giám khảo trên 12 model hoạt động; các ô còn lại chấm tự động bằng bộ chấm xác định như `exact_match`, `mcq`, `tool_call`, `code_tests`, `sql_exec`, `json_extract`, hoặc trượt luật định dạng IFEval).

| Model được chấm | Hãng | Tổng ô giám khảo (`train+val` / `test`) | Phân bố giám khảo (`tên: số ô`) | Chéo hãng? |
|---|---|---:|---|:---:|
| `chat-gemini-4-carbon` | Google | 578 (`534` / `44`) | `claude-sonnet-5-5`: **577**; `gemini-4-neon-high`: **1** (`sangtao_0517`*) | 99,8% (chỉ trừ 1 ô*) |
| `chat-gemini-4-neon` | Google | 578 (`534` / `44`) | `claude-sonnet-5-5-antigravity`: **574**; `claude-sonnet-5-5`: **4** | **100%** |
| `chat-gemini-4-hydrogen` | Google | 572 (`528` / `44`) | `claude-sonnet-5-5`: **571**; `gemini-4-neon-high`: **1** (`sangtao_0517`*) | 99,8% (chỉ trừ 1 ô*) |
| `gemini-3.1-flash-lite` | Google | 1.347 (`1.247` / `100`) | `qwen3.5-plus`: **1.217**; `grok-4.7`: **120**; `deepseek-v4-flash`: **5**; `claude-sonnet-5-5`: **5** | **100%** |
| `chat-claude-opus-5-5` | Anthropic | 197 (`154` / `43`) | `gemini-4-neon-high-chat`: **133**; `gemini-4-neon-high`: **64** | **100%** |
| `chat-claude-sonnet-5-5` | Anthropic | 573 (`530` / `43`) | `gemini-4-neon-high`: **424**; `gemini-4-neon-high-chat`: **149** | **100%** |
| `chat-claude-haiku-5-5` | Anthropic | 1.356 (`1.254` / `102`) | `gemini-ultra-chat`: **1.355**; `gemini-4-neon-high`: **1** | **100%** |
| `chat-gpt-6.2-sol` | OpenAI | 576 (`532` / `44`) | `gemini-4-neon-high`: **442**; `gemini-4-neon-high-chat`: **134** | **100%** |
| `chat-gpt-6.2-astra` | OpenAI | 147 (`135` / `12`) | `gemini-4-neon-high-chat`: **136**; `gemini-4-neon-high`: **11** | **100%** |
| `gpt-5.6-luna` | OpenAI | 1.357 (`1.255` / `102`) | `gemini-3.8-flash`: **1.355**; `gemini-4-neon-high`: **2** | **100%** |
| `deepseek-v4-flash` | DeepSeek | 1.361 (`1.262` / `99`) | `gemini-3.8-flash`: **1.360**; `gemini-4-neon-high`: **1** | **100%** |
| `qwen-flash` | Alibaba | 1.335 (`1.236` / `99`) | `gemini-3.8-flash`: **1.332**; `gemini-4-neon-high`: **3** | **100%** |
| *`claude-haiku-5-5` (bỏ khỏi fit)* | *Anthropic* | *115 (`103` / `12`)* | *`gemini-3.8-flash`: **115*** | *100%* |

*\*Ngoại lệ duy nhất còn lại trên toàn ma trận (2 / 9.982 ô = 0,02%):* `sangtao_0517` (`Sáng tạo`, `train`, thiếu trong bản rút gọn `set_23/jbatch_001_rutgon.md`) của `chat-gemini-4-carbon` (`set_23_018`) và `chat-gemini-4-hydrogen` (`set_23_005`), đều giữ nguyên điểm cũ `gemini-4-neon-high` (`9.0`, `pass = True`). Không còn bất kỳ ô Google tự chấm nào khác trên cả `matrix.jsonl` lẫn `matrix_manual.jsonl`.

---

## 6. So với v2

Mục này so sánh trực tiếp **bản cuối** với **v2** (bản sau khi mới chỉ hiệu chỉnh `Neon`, chưa hiệu chỉnh `Carbon`, `Hydrogen` và `set_23`), đồng thời ghi chú biến động riêng của bước cuối (`v3 → cuối`: hiệu chỉnh `Hydrogen` + `set_23`).

### 6.1 Chỉ số Kiểm tra chéo (10-fold CV, `seed = 42`): v2 vs v3 vs Bản cuối

| Mô hình | Log-loss v2 | Log-loss v3 | **Log-loss Cuối** | $\Delta$ LL (vs v2) | AUC v2 | AUC v3 | **AUC Cuối** | $\Delta$ AUC (vs v2) | Brier v2 | **Brier Cuối** | ECE v2 | ECE v3 | **ECE Cuối** | $\Delta$ ECE (vs v2) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `baseline` (`model × nhóm`) | 0,4022 | 0,4065 | **0,4097** | +0,0075 | 0,7006 | 0,6957 | **0,6947** | -0,0059 | 0,1239 | **0,1266** | 0,0033 | 0,0040 | **0,0041** | +0,0008 |
| `fixed` (Rasch, $a=1$) | 0,2846 | 0,2890 | **0,2916** | +0,0070 | 0,8741 | 0,8715 | **0,8713** | -0,0028 | 0,0837 | **0,0861** | 0,0111 | 0,0099 | **0,0105** | -0,0006 |
| **`item` (chọn ở mọi bản)** | **0,2829** | **0,2866** | **0,2886** | **+0,0057** | **0,8777** | **0,8759** | **0,8761** | **-0,0016** | **0,0833** | **0,0854** | **0,0067** | **0,0063** | **0,0046** | **-0,0021** |
| `subtype` | 0,3426 | 0,3473 | **0,3496** | +0,0070 | 0,8622 | 0,8595 | **0,8599** | -0,0023 | 0,0875 | **0,0897** | 0,0471 | 0,0469 | **0,0464** | -0,0007 |

- **Giải thích dịch chuyển CV**:
  - Giống hiện tượng từ v1 → v2 → v3, log-loss tăng đồng loạt ở cả 4 mô hình (kể cả `baseline` `+0,0075`, `fixed` `+0,0070`, `subtype` `+0,0070`) vì **entropy nhãn tăng** khi `Carbon` và `Hydrogen` không còn bị đẩy sát trần `95%–98%` ở `Sáng tạo` (`Carbon` `98,2% → 90,6%`, `Hydrogen` `91,5% → 81,2%`) và `Kiến thức` (`Carbon` `82,4% → 77,4%`, `Hydrogen` `77,1% → 73,1%`).
  - Trong 4 mô hình, **`item` tăng log-loss ít nhất (`+0,0057`) và giữ AUC tốt nhất (`-0,0016` so với v2, thậm chí nhích `+0,0002` từ v3 → cuối)**, đồng thời **ECE giảm sâu `-31%` từ `0,0067` xuống `0,0046`**.

### 6.2 So sánh $\theta$ từng model × nhóm (v2 → Bản cuối) và biến động $\Delta\theta$

Bảng dưới ghi dạng `v2 → Cuối (Δ)` cho từng ô (riêng `Astra` là kết quả `fit_new_model` trên tập đầy đủ 404 ô `train+val`).

| Model | Hạng v2 → Cuối | $\theta_{\text{chung}}$ (v2 → Cuối, $\Delta$) | TB 6 nhóm (v2 → Cuối, $\Delta$) | Biến đổi | Hành động | Kiến thức | Suy luận | Sáng tạo | Đọc |
|---|:---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`chat-gemini-4-carbon`** | **#1 → #1** | **+4,089 → +3,737 (-0,352)** | **+4,26 → +3,89 (-0,37)** | **+4,60 → +4,18 (-0,42)** | +3,32 → +3,23 (-0,09) | **+3,84 → +3,54 (-0,30)** | +4,60 → +4,47 (-0,12) | **+5,03 → +3,89 (-1,14)** | +4,16 → +4,05 (-0,12) |
| `chat-gemini-4-neon` | #2 → #2 | +3,719 → +3,722 (+0,003) | +3,87 → +3,88 (0,00) | +4,38 → +4,38 (-0,01) | +3,53 → +3,50 (-0,03) | +3,30 → +3,31 (0,00) | +4,49 → +4,47 (-0,02) | +3,68 → +3,78 (+0,10) | +3,85 → +3,83 (-0,02) |
| **`chat-gpt-6.2-sol`** | **#5 → #3** | +3,453 → +3,451 (-0,001) | +3,60 → +3,60 (0,00) | +4,25 → +4,25 (0,00) | +2,70 → +2,68 (-0,02) | +3,02 → +3,01 (-0,01) | +3,66 → +3,64 (-0,02) | +4,07 → +4,12 (+0,06) | +3,88 → +3,86 (-0,02) |
| `chat-claude-opus-5-5` | #4 → #4 | +3,493 → +3,450 (-0,042) | +3,64 → +3,59 (-0,04) | +3,99 → +3,95 (-0,04) | +3,42 → +3,39 (-0,04) | +3,38 → +3,33 (-0,05) | +3,74 → +3,71 (-0,03) | +3,56 → +3,48 (-0,08) | +3,74 → +3,70 (-0,03) |
| **`chat-gemini-4-hydrogen`** | **#3 → #5** | **+3,670 → +3,430 (-0,240)** | **+3,82 → +3,57 (-0,25)** | **+4,14 → +4,00 (-0,14)** | +3,63 → +3,55 (-0,08) | **+3,38 → +3,16 (-0,22)** | +4,10 → +4,02 (-0,07) | **+3,71 → +2,80 (-0,91)** | +3,99 → +3,91 (-0,08) |
| `chat-claude-sonnet-5-5` | #6 → #6 | +3,190 → +3,188 (-0,002) | +3,32 → +3,32 (0,00) | +3,83 → +3,83 (0,00) | +3,53 → +3,51 (-0,02) | +2,55 → +2,53 (-0,02) | +3,83 → +3,81 (-0,02) | +2,95 → +3,01 (+0,06) | +3,25 → +3,23 (-0,02) |
| `gpt-5.6-luna` | #7 → #7 | +2,349 → +2,347 (-0,002) | +2,45 → +2,44 (0,00) | +3,26 → +3,27 (+0,01) | +1,66 → +1,65 (-0,01) | +2,04 → +2,02 (-0,02) | +2,29 → +2,27 (-0,01) | +2,53 → +2,57 (+0,04) | +2,90 → +2,88 (-0,01) |
| `deepseek-v4-flash` | #8 → #8 | +2,141 → +2,139 (-0,002) | +2,23 → +2,23 (0,00) | +2,11 → +2,11 (-0,01) | +1,39 → +1,38 (-0,01) | +1,87 → +1,86 (-0,01) | +3,14 → +3,13 (-0,02) | +2,65 → +2,69 (+0,04) | +2,21 → +2,20 (-0,01) |
| `chat-claude-haiku-5-5` | #9 → #9 | +2,041 → +2,035 (-0,005) | +2,13 → +2,12 (-0,01) | +3,20 → +3,20 (-0,01) | +2,60 → +2,58 (-0,02) | +1,09 → +1,09 (0,00) | +2,42 → +2,41 (-0,01) | +1,12 → +1,14 (+0,02) | +2,32 → +2,30 (-0,01) |
| `gemini-3.1-flash-lite` | #10 → #10 | +1,667 → +1,660 (-0,007) | +1,74 → +1,73 (-0,01) | +2,67 → +2,67 (0,00) | +0,50 → +0,49 (-0,01) | +1,63 → +1,64 (0,00) | +0,86 → +0,85 (-0,01) | +1,74 → +1,73 (-0,01) | +3,01 → +3,00 (-0,01) |
| `qwen-flash` | #11 → #11 | +1,018 → +1,017 (-0,001) | +1,06 → +1,06 (0,00) | +1,14 → +1,13 (0,00) | +0,75 → +0,73 (-0,01) | +0,88 → +0,87 (-0,01) | +0,65 → +0,64 (-0,01) | +1,12 → +1,15 (+0,04) | +1,84 → +1,83 (-0,01) |
| *`chat-gpt-6.2-astra` (`fit_new_model`)* | *~#6 → ~#6* | *+3,223 → +3,181 (-0,042)* | *+3,36 → +3,31 (-0,04)* | *+3,37 → +3,34 (-0,03)* | *+2,79 → +2,75 (-0,04)* | *+2,89 → +2,84 (-0,05)* | *+3,53 → +3,49 (-0,03)* | *+3,88 → +3,80 (-0,08)* | *+3,70 → +3,66 (-0,03)* |

### 6.3 Thay đổi thứ hạng (v2 → Bản cuối) và tác động thực chất

1. **Thứ hạng tổng thể (11 model chính)**:
   - **Top 2 tách biệt rõ ràng**: `#1 chat-gemini-4-carbon` (`+3,89`) và `#2 chat-gemini-4-neon` (`+3,88`) gần như hòa nhau (chênh `0,01`), bỏ xa phần còn lại gần `+0,29` (> 2,5 SE).
   - **Đảo hạng ở cụm `#3–#5`**: sau khi `chat-gemini-4-hydrogen` được hiệu chỉnh giám khảo sang `claude-sonnet-5-5` (giảm ròng `-46` ô trên `train+val`, $\theta_{\text{chung}}$ giảm `-0,240`, `mean_6g` giảm `-0,25`), **`Hydrogen` rơi từ `#3 → #5`** (`+3,82 → +3,57`). Nhờ đó **`chat-gpt-6.2-sol` nhảy vọt `#5 → #3`** (`+3,60`, nhỉnh hơn `#4 chat-claude-opus-5-5` `+3,59` đúng `0,001` ở $\theta_{\text{chung}}$ — thực chất 3 model `Sol`, `Opus`, `Hydrogen` tạo thành một cụm sát nút trong biên độ `0,03`).
   - Các vị trí `#6` đến `#11` hoàn toàn ổn định (`Sonnet`, `Luna`, `DeepSeek`, `Haiku`, `Flash-Lite`, `Qwen`), với $|\Delta\theta_{\text{chung}}| \le 0{,}007$ (riêng `Opus` giảm nhẹ `-0,042` do chỉ có 532 ô và chia sẻ nhiều câu khó Sáng tạo/Kiến thức).
2. **Thứ hạng theo từng nhóm (v2 → Bản cuối)** — 3/6 nhóm có đổi hạng, tất cả đều đến từ việc gỡ thiên lệch tự chấm của `Carbon` và `Hydrogen`:
   - **Sáng tạo** (biến động mạnh nhất): `Carbon` rơi `#1 → #2` (`+5,03 → +3,89`, `-1,14`); **`Sol` lên `#1`** (`#2 → #1`, `+4,12`); `Neon` lên `#4 → #3` (`+3,78`); `Opus` lên `#5 → #4` (`+3,48`); `Sonnet` lên `#6 → #5` (`+3,01`); và **`Hydrogen` rơi sâu `#3 → #6`** (`+3,71 → +2,80`, `-0,91`, xuống dưới cả `Sonnet`!).
   - **Biến đổi**: `Carbon` rơi `#1 → #3` (`+4,60 → +4,18`, `-0,42`); **`Neon` lên `#1`** (`+4,38`) và `Sol` lên `#2` (`+4,25`).
   - **Kiến thức**: `Carbon` giữ `#1` (`+3,54`), nhưng **`Hydrogen` rơi `#2 → #4`** (`+3,38 → +3,16`, `-0,22`), nhường `#2` cho `Opus` (`+3,33`) và `#3` cho `Neon` (`+3,31`).
   - **Hành động, Suy luận, Đọc**: giữ nguyên 100% thứ hạng cả 11 model (`Hydrogen` giữ `#1 Hành động` `+3,55`; `Carbon`/`Neon` đồng `#1–#2 Suy luận` `+4,47`; `Carbon` giữ `#1 Đọc` `+4,05`).
3. **Tổng kết cho Router**: Với cả 3 model Gemini 4 cùng chịu chuẩn chấm chéo hãng `claude-sonnet-5-5` và `ECE = 0,0046`, bộ tham số `data/router/irt_params.json` đạt trạng thái nhất quán và công bằng nhất để làm nền huấn luyện / đánh giá router:
   - **Biến đổi**: `Neon` (`+4,38`), `Sol` (`+4,25`).
   - **Hành động**: `Hydrogen` (`+3,55`), `Sonnet` (`+3,51`), `Neon` (`+3,50`).
   - **Kiến thức**: `Carbon` (`+3,54`), `Opus` (`+3,33`), `Neon` (`+3,31`).
   - **Suy luận**: `Carbon` (`+4,47`), `Neon` (`+4,47`), `Hydrogen` (`+4,02`).
   - **Sáng tạo**: `Sol` (`+4,12`), `Carbon` (`+3,89`), `Astra` (`+3,80`), `Neon` (`+3,78`).
   - **Đọc**: `Carbon` (`+4,05`), `Hydrogen` (`+3,91`), `Sol` (`+3,86`).

---

## 7. Kiểm chứng giả định điền ô thiếu ("model yếu đúng → model mạnh đúng")

**Bối cảnh.** Ma trận thiếu dữ liệu theo thiết kế (MAR): 7 model mạnh chỉ làm 377 câu mốc + 1.473 câu khó; **2.134 câu** mà cả 5 model tầng 1 đều đúng thì model mạnh không làm. Khi cần điền các ô này, dùng giả định model mạnh đúng với xác suất **0,99**.

**Cách kiểm.** Trên 377 câu mốc (mọi model đều làm), lấy **214 câu** cả 5 model yếu (`qwen-flash`, `gpt-5.6-luna`, `gemini-3.1-flash-lite`, `deepseek-v4-flash`, `chat-claude-haiku-5-5`) đều đạt, rồi xem 7 model mạnh có trượt không: 214 × 7 = **1.498 ô**.

**Kết quả.** Model mạnh trượt **13/1.498 ô (0,87%)** trên **9 câu**. Rà từng ô (chi tiết: `reports/router/easy_items_strong_fail.md`):

| Loại | Ô | Câu (model trượt) | Nguyên nhân |
|---|---:|---|---|
| **A — Model mạnh trượt thật** | **4** | `hanhdong_0869` (Astra), `hanhdong_0798` (Astra), `sangtao_0656` (Sol), `doc_0068` (Carbon) | Astra tự đổi giá trị tham số trái mô tả schema (`"in_progress"` thay `"đang thực hiện"`; `true` thay `1`); Sol né bản quyền quá mức, tự bịa truyện thay vì viết *Ninja Gaiden 1*; Carbon chọn "trung lập" thay "tiêu cực" ở tin ngân hàng giọng thống kê (ranh giới mỏng) |
| **B — Lỗi bộ chấm / giám khảo** | **7** | `hanhdong_0931` (Sol, Astra); `sangtao_0471` (Opus); `sangtao_0065` (Hydrogen); `sangtao_0953` (Sonnet, Carbon, Hydrogen) | `tool_call` chưa chuẩn hóa ngày (`2024-04-20` vs `20/04/2024`, schema không quy định định dạng); giám khảo `llm_judge` chấm lệch quanh ngưỡng 6/7 trên câu mở không rubric (cùng cách trả lời, điểm khác nhau) |
| **C — Đề nguồn mơ hồ** | **2** | `sangtao_0880` (Neon, Carbon) | Câu Đúng/Sai về ISO 9001:2015 không có đáp án chuẩn; "Đúng về tinh thần" và "Sai về nguyên văn Điều 5.3" đều hợp lý |

**Kết luận.**
- Tỉ lệ model mạnh trượt **thật** trên câu dễ: **4/1.498 ô = 0,27%**, thấp hơn mức 1% giả định → giá trị **0,99** là thận trọng và hợp lý.
- 3/4 lỗi thật thuộc dòng GPT và mang tính hệ thống (Astra không bám mô tả tham số tool; Sol quá thận trọng về bản quyền); IRT đã phản ánh qua θ, không cần xử lý riêng.
- 9 ô loại B/C được **giữ nguyên, không sửa** (quyết định 2026-12-06): đây là nhiễu chấm ở mức rất nhỏ (9/≈30.000 ô), ảnh hưởng không đáng kể tới θ. Ghi nhận để lưu ý khi dùng kết quả: bộ chấm `tool_call` chưa chuẩn hóa định dạng ngày; `llm_judge` trên câu mở không rubric có nhiễu quanh ngưỡng đạt.
