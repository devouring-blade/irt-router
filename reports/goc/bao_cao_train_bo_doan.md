# Báo cáo Fit lại IRT và Huấn luyện lại Router trên `data/gateway/v1` (Đã chốt `D_fast_B1_C4_lgbm_iso`, chờ duyệt mở Test)

> **Trạng thái hiện tại:** Đã hoàn tất **Bước 1, Bước 2, Bước 3, Bước 4**:
> - Đã đổi cấu hình chốt sang **`D_fast_B1_C4_lgbm_iso`** (`intfloat/multilingual-e5-small` 512 token chế độ B1 + 31 đặc trưng số v1 + C4 `meta.domain`/`meta.use_case` + LightGBM PCA-64 + isotonic), bỏ hẳn biến thể 128 token và bỏ cột điều kiện `p95 ≤ 150 ms`, chỉ ghi `p50 / p95` thực đo trên CPU 1 luồng.
> - Đã xóa hoàn toàn `cost_filled_mat`, `latency_filled_mat` và `imputed_mask` khỏi mọi phép đánh giá; `apgr_oof_real` chỉ tính trên đúng **1.987 câu train có đủ 11/11 ô thật** (hai mốc rẻ nhất / mạnh nhất cũng tính trên đúng 1.987 câu này); bảng Bước 4 khớp 100% với `data/gateway/latency_public.json`.
> - Tập **test 305 câu hoàn toàn chưa chạm (0 ô test được đọc)**, đang chờ duyệt để chạy một lần duy nhất.

---

## 1. Bước 1: Dữ liệu `data/gateway/v1` và chuẩn bị ô fit

| Hạng mục | Số lượng | Ghi chú |
|---|---:|---|
| Tổng số câu `requests.jsonl` | 3.865 | `old_v1`: 3.207 câu; `new_v1`: 658 câu; 0 câu trùng `excluded_items.json` cũ |
| Tập `train` / Tập `test` | 3.560 / 305 | `test` tách riêng tuyệt đối, 0 ô điền, chưa chạm |
| Tổng số ô trong `matrix.jsonl` | 34.376 | 100% `pass` kiểu boolean, `error: null` |
| Ô thật trên `train` của 11 model chính | **29.767** | **1.987** câu train có đủ 11/11 ô thật (dùng tính `apgr_oof_real`) |
| Câu dễ trên `train` (cả 5 model yếu đều `pass`) | 2.331 / 3.560 (65,48%) | Kiểm chứng trên 4.602 ô thật của 6 model mạnh ở câu dễ train: **4.588/4.602 = 99,70% đúng** |
| Ô điền (`pass=True` trong bộ nhớ **chỉ khi fit IRT**) | **9.384** | 1.564 câu dễ thiếu × 6 model mạnh (không ghi ra đĩa, không dùng khi đánh giá) |
| **Tổng ô đưa vào fit IRT 11 model chính** | **39.151** | `29.767` ô thật + `9.384` ô điền (chỉ thiếu 9 ô / 39.160) |
| Ô thật của `chat-gpt-6.2-astra` | Train: **1.083** / Test: **173** | Không đưa vào fit chính; ước lượng riêng bằng `fit_new_model` |
| Ô thật trên `test` của 11 model chính | **3.353** | 10 model đủ 305/305; `deepseek-v4-flash` có 303/305 (thiếu `kienthuc_0066`, `sangtao_0525`) |

---

## 2. Bước 2: Kết quả Fit IRT 2PL đa nhóm

### 2.1. Chọn `a_mode` bằng 10-fold CV giấu 10% ô thật trên train (`n = 29.767` ô thật)
*(Điền câu dễ được tính lại nghiêm ngặt bên trong từng fold chỉ từ 90% ô thật không bị giấu; chỉ chấm trên ô thật bị giấu.)*

| Cấu hình IRT | Log-loss (ô thật) | AUC (ô thật) | Brier | ECE (10 bin) | Kết luận |
|---|---:|---:|---:|---:|---|
| Mốc nền (tỉ lệ đúng model × nhóm) | 0,2746 | 0,7767 | 0,0798 | 0,0022 | Mốc cơ sở |
| `fixed` (1PL / Rasch, $a=1$) | 0,2042 | 0,8889 | 0,0580 | 0,0067 | Kém hơn 2PL theo câu |
| **`item` (2PL mỗi câu một $a_i$)** | **0,2027** | **0,8912** | **0,0575** | **0,0055** | **Được chọn (thắng `subtype` cả 10/10 fold)** |
| `subtype` (2PL mỗi subtype một $a$) | 0,2561 | 0,8693 | 0,0762 | 0,0381 | Kém hiệu chỉnh và log-loss cao hơn rõ rệt |

### 2.2. Bảng $\theta$ từng model × nhóm trên `v1` (`a_mode="item"`, bootstrap `B=100`, `seed=42`) so với lần fit cũ

| Model | TB 6 nhóm mới (± SE) | TB 6 nhóm cũ | $\Delta$ TB | $\theta_{\text{chung}}$ mới | Đọc | Biến đổi | Kiến thức | Suy luận | Sáng tạo | Hành động |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `qwen-flash` | **1,20** ± 0,06 | 1,04 | +0,16 | 1,15 | 1,62 | 1,01 | 0,87 | 0,84 | 1,30 | 1,56 |
| `gemini-3.1-flash-lite` | **2,02** ± 0,08 | 1,74 | +0,28 | 1,94 | 3,11 | 2,76 | 1,77 | 1,05 | 2,10 | 1,31 |
| `chat-claude-haiku-5-5` | **2,73** ± 0,08 | 2,03 | +0,70 | 2,62 | 2,99 | 3,95 | 1,12 | 2,80 | 1,55 | 3,95 |
| `gpt-5.6-luna` | **3,14** ± 0,08 | 2,47 | +0,67 | 3,01 | 3,53 | 3,73 | 2,30 | 3,06 | 2,93 | 3,30 |
| `deepseek-v4-flash` | **3,30** ± 0,09 | 2,25 | +1,05 | 3,16 | 4,02 | 3,53 | 2,19 | 3,81 | 3,35 | 2,87 |
| `chat-claude-sonnet-5-5` | **4,13** ± 0,10 | 3,35 | +0,78 | 3,97 | 4,61 | 4,87 | 2,85 | 4,47 | 3,63 | 4,36 |
| `chat-gemini-4-hydrogen` | **4,51** ± 0,11 | 3,68 | +0,83 | 4,33 | 5,24 | 4,77 | 3,90 | 4,62 | 3,63 | 4,90 |
| `chat-gpt-6.2-sol` | **4,65** ± 0,12 | 3,78 | +0,88 | 4,47 | 5,05 | 4,90 | 3,65 | 4,98 | 4,99 | 4,36 |
| `chat-claude-opus-5-5` | **4,79** ± 0,12 | 4,01 | +0,77 | 4,59 | 5,51 | 5,29 | 3,96 | 4,87 | 4,46 | 4,62 |
| `chat-gemini-4-neon` | **4,97** ± 0,13 | 4,03 | +0,94 | 4,77 | 5,48 | 5,17 | 4,09 | 5,10 | 4,70 | 5,29 |
| `chat-gemini-4-carbon` | **5,01** ± 0,14 | 4,04 | +0,97 | 4,81 | 5,62 | 5,10 | 4,28 | 5,05 | 4,79 | 5,22 |
| `chat-gpt-6.2-astra` *(riêng, 1.083 ô thật)* | **4,50** *(SD 0,34)* | 3,74 *(có điền)* | +0,76 | 4,32 ± 0,26 | 4,77 | 4,71 | 3,54 | 4,61 | 5,06 | 4,30 |

---

## 3. Bước 3: Toàn bộ kết quả thử nghiệm bộ đoán (5-fold OOF trên train) và cấu hình được chọn

- `log_loss`, `AUC`, `ECE`: chấm trên đúng **`29.767` ô thật** của phần giấu (5-fold `StratifiedGroupKFold` theo `provenance.group_id`, `seed=42`, bootstrap `B=200` theo câu).
- `apgr_oof_real`: tính **chỉ trên `1.987` câu train có đủ 11/11 ô thật** (`cost_usd_mat` và `pass_mat` thật 100%, hai mốc rẻ nhất và mạnh nhất cũng tính trên đúng 1.987 câu đó; 0 ô điền).
- `p50 / p95 1T (ms)` và `RAM đỉnh (MB)`: đo thực nghiệm batch=1 trên CPU 1 luồng (`torch.set_num_threads(1)`, mẫu 100 câu train phân tầng).

| Vòng | Cấu hình | Mô tả ngắn | Log-loss ± KTC 95% | $\Delta$ LL cặp so với tốt nhất | AUC | ECE | Đúng nhóm | `apgr_oof_real` (1.987 câu) | p50 / p95 1T (ms) | RAM đỉnh (MB) |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| A | `A1_C0_e5_base` | **Mốc gốc C0**: `e5-base` (512) + 31 đặc trưng v1 + MLP-64 + isotonic | 0,2647 ± 0,0116 `[0,2534; 0,2766]` | `+0,0183 [+0,0116; +0,0259]` | 0,8169 | 0,0056 | 93,09% | 0,8264 | 425,0 / 1563,6 | 1222,1 |
| A | **`A2_e5_small`** | `e5-small` (512) + 31 đặc trưng v1 + MLP-64 + isotonic *(Thắng Vòng A)* | **0,2583** ± 0,0120 `[0,2468; 0,2709]` | `+0,0119 [+0,0075; +0,0161]` | 0,8070 | 0,0048 | 91,71% | 0,8353 | 146,2 / 598,8 | 963,0 |
| A | `A3_gte_base` | `gte-multilingual-base` (8192) + 31 đặc trưng v1 + MLP-64 + isotonic | 0,2595 ± 0,0110 `[0,2474; 0,2694]` | `+0,0130 [+0,0077; +0,0176]` | 0,8068 | 0,0035 | 91,88% | 0,8310 | 682,9 / 8798,7 | 1214,1 |
| A | `A4_bge_m3` | `bge-m3` (8192) — **Bỏ qua**: pilot 50 câu ước tính **8,15 giờ > 3 giờ** | *BỎ QUA* | — | — | — | — | — | 1725,4 / 23865,9 | 1506,4 |
| B | `B2_e5_small_headtail` | `e5-small` 256 đầu + 256 cuối + 31 đặc trưng v1 + MLP-64 + isotonic | 0,2578 ± 0,0117 `[0,2466; 0,2699]` | `+0,0113 [+0,0070; +0,0152]` | 0,8078 | 0,0048 | 92,02% | 0,8361 | 190,4 / 760,6 | 872,5 |
| B | `B3_e5_small_split2` | `e5-small` tách 2 vector (câu hỏi cuối + phần còn lại) | 0,2599 ± 0,0121 `[0,2484; 0,2726]` | `+0,0134 [+0,0092; +0,0179]` | 0,8042 | 0,0030 | 87,89% | 0,7992 | 161,7 / 721,2 | 990,4 |
| B | **`B4_e5_small_chunk`** | `e5-small` chia khúc 512 khi câu dài, TB vector *(Thắng Vòng B)* | **0,2570** ± 0,0115 `[0,2463; 0,2693]` | `+0,0106 [+0,0066; +0,0145]` | 0,8085 | 0,0041 | 91,69% | 0,8450 | 199,9 / 1560,5 | 983,0 |
| C | `C1_tools` | `B4` + 7 đặc trưng cấu trúc tools | 0,2633 ± 0,0122 `[0,2511; 0,2756]` | `+0,0169 [+0,0124; +0,0215]` | 0,7963 | 0,0025 | 88,09% | 0,8321 | 199,9 / 1560,5 | 983,0 |
| C | `C2_content` | `B4` + 8 dấu hiệu nội dung (số, code, toán, bảng, câu hỏi) | 0,2586 ± 0,0118 `[0,2479; 0,2715]` | `+0,0121 [+0,0084; +0,0159]` | 0,8098 | 0,0056 | 92,13% | 0,8342 | 199,9 / 1560,5 | 983,0 |
| C | `C3_constraints` | `B4` + 6 đặc trưng ràng buộc đề & JSON | 0,2597 ± 0,0115 `[0,2484; 0,2714]` | `+0,0132 [+0,0092; +0,0167]` | 0,8049 | 0,0038 | 92,25% | 0,8528 | 199,9 / 1560,5 | 983,0 |
| C | **`C4_metadata`** | `B4` + 21 one-hot `domain` & `use_case` (dropout 20%) *(Thắng Vòng C)* | **0,2486** ± 0,0110 `[0,2388; 0,2608]` | `+0,0022 [-0,0009; +0,0052]` | 0,8247 | 0,0055 | 98,03% | 0,8434 | 199,9 / 1560,5 | 983,0 |
| C_check | `C4_metadata_blank30pct_check` | Kiểm bền vững `C4` khi **bỏ trống 30%** `domain`/`use_case` lúc chạy | 0,2529 ± 0,0115 `[0,2423; 0,2652]` | `+0,0065 [+0,0029; +0,0097]` | 0,8166 | 0,0036 | 96,26% | 0,8487 | 199,9 / 1560,5 | 983,0 |
| C | `C5_knn10` | `B4` + 13 đặc trưng $k=10$ láng giềng gần nhất trong fold | 0,2551 ± 0,0120 `[0,2435; 0,2676]` | `+0,0087 [+0,0045; +0,0124]` | 0,8157 | 0,0055 | 93,82% | 0,8199 | 199,9 / 1560,5 | 983,0 |
| C | `C_combined_C4_C5` | `B4` + gộp `C4 + C5` (2 nhóm cải thiện ở Vòng C) | 0,2503 ± 0,0119 `[0,2390; 0,2628]` | `+0,0038 [-0,0008; +0,0087]` | 0,8262 | 0,0030 | 98,06% | 0,8289 | 199,9 / 1560,5 | 983,0 |
| D | `D2_mlp256_iso` | `B4 + C4` + MLP-256 (dropout 0,3) + isotonic | 0,2465 ± 0,0113 `[0,2358; 0,2584]` | `+0,0000 [-0,0032; +0,0031]` | 0,8276 | 0,0048 | 98,31% | 0,8445 | 200,2 / 1560,8 | 983,0 |
| D | `D3_linear_iso` | `B4 + C4` + Đầu tuyến tính + isotonic | 0,2514 ± 0,0112 `[0,2405; 0,2629]` | `+0,0049 [+0,0014; +0,0081]` | 0,8202 | 0,0057 | 96,38% | 0,8214 | 199,9 / 1560,5 | 983,0 |
| D | `D4_lightgbm_pca64_iso` | `B4 + C4` + LightGBM (PCA-64 + đặc trưng) + isotonic | 0,2468 ± 0,0112 `[0,2359; 0,2584]` | `+0,0003 [-0,0021; +0,0028]` | 0,8192 | **0,0015** | 98,88% | **0,8605** | 200,8 / 1561,4 | 983,0 |
| D | `D_cal_mlp256_temperature` | `B4 + C4` + MLP-256 + hiệu chỉnh Temperature | 0,2469 ± 0,0115 `[0,2360; 0,2591]` | `+0,0004 [-0,0033; +0,0039]` | 0,8304 | 0,0108 | 98,31% | 0,8363 | 200,2 / 1560,8 | 983,0 |
| D | `D_cal_mlp256_platt` | `B4 + C4` + MLP-256 + hiệu chỉnh Platt | 0,2470 ± 0,0114 `[0,2362; 0,2591]` | `+0,0006 [-0,0031; +0,0062]` | 0,8302 | 0,0106 | 98,31% | 0,8350 | 200,2 / 1560,8 | 983,0 |
| D *(đối chứng)* | `D5_direct11_no_irt_iso` | *Bỏ IRT*: dự đoán thẳng 11 đầu sigmoid + isotonic | 0,2381 ± 0,0108 `[0,2279; 0,2495]` | `-0,0084 [-0,0122; -0,0048]` | 0,8386 | 0,0032 | — | 0,7720 | 199,9 / 1560,5 | 983,0 |
| **D_fast (CHỐT)** | **`D_fast_B1_C4_lgbm_iso`** | **`e5-small` B1 512 tok (không chia khúc) + 31 đặc trưng + C4 + LightGBM PCA-64 + iso** | **0,2465** ± 0,0122 `[0,2344; 0,2587]` | **`+0,0000` (Tốt nhất IRT)** | 0,8186 | 0,0018 | **98,99%** | 0,8579 | **147,1 / 599,7** *(ONNX: 133,7 / 606,7)* | **963,0** |
| D_fast | `D_fast_B1_C4_mlp64_iso` | `e5-small` B1 512 tok (không chia khúc) + 31 đặc trưng + C4 + MLP-64 + iso | 0,2525 ± 0,0120 `[0,2416; 0,2656]` | `+0,0060 [+0,0016; +0,0115]` | 0,8249 | 0,0052 | 98,01% | 0,8488 | 146,2 / 598,8 | 963,0 |

### Cấu hình được chọn (`data/router/v1/predictor_chosen.json`)
- **Chốt:** `D_fast_B1_C4_lgbm_iso` (`intfloat/multilingual-e5-small` 512 token chế độ B1 cắt đầu, không chia khúc + `31 đặc trưng số v1` + `21 đặc trưng one-hot C4 meta.domain/meta.use_case` + `LightGBM trên PCA-64 embedding` + `isotonic`).
- **Lý do:** Đạt log-loss 5-fold OOF thấp nhất trong các cấu hình IRT (`0,24647 ± 0,0122 [0,23436; 0,25867]`, ngang `D2_mlp256_iso` `0,24648` và `D4_lightgbm_pca64_iso` `0,24678`), `apgr_oof_real = 0,8579` trên 1.987 câu đủ 11 ô thật (vượt mốc gốc `C0` `0,8264` là `+3,14` điểm % và vượt mốc bỏ IRT `D5` `0,7720` là `+8,58` điểm %), `ECE = 0,0018`, đoán đúng nhóm `98,99%`, đồng thời đơn giản và nhanh gấp `2,6×` ở `p95` so với nhánh chia khúc `B4` (CPU 1 luồng: `p50 = 147,1 ms`, `p95 = 599,7 ms` trên PyTorch; `p50 = 133,7 ms`, `p95 = 606,7 ms` trên ONNX; `RAM đỉnh = 963,0 MB ≤ 2 GB`).

---

## 4. Bước 4: Bảng chi phí quy đổi và độ trễ ước tính trên tập Train (chỉ từ ô thật)

- **Ghi chú chi phí:** Giá chính hãng từ `data/router/models.yaml` (USD / 1M token). Các model chạy qua chat (`chat-*` và 610 ô train `new_v1` của `gpt-5.6-luna`) là **chi phí quy đổi** từ số ký tự theo tỷ lệ Mục 13.5 (`in_vi = 2,851`, `in_en = 4,087`, `out_vi = 2,940`, `out_en = 3,811` ký tự/token; riêng `chat-gemini-4-neon` mượn đơn giá `gemini-4-carbon` `4,0 / 20,0` USD/1M). Chỉ tính trên ô thật của từng model (`n_train_real_cells`).
- **Ghi chú độ trễ (bắt buộc):** Mọi số độ trễ phản hồi LLM dưới đây là **độ trễ ước tính từ số đo công bố trên API chính hãng (Artificial Analysis), không phải đo trực tiếp** (`ttfat_s + token_trả_lời / tok_s` từ `data/gateway/latency_public.json`; riêng `qwen-flash` là số gần đúng từ TrustedRouter/OpenRouter).

| Thứ tự rẻ → đắt | Model | Số ô train thật | Nguồn token | Đơn giá vào / ra ($/1M) | Chi phí TB train ($ / 1.000 câu) | `ttfat_s` (s) | `tok_s` | Trung vị độ trễ ước tính train (s) | p90 độ trễ ước tính train (s) | `context_window` (Mục 6c) |
|---:|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `chat-claude-haiku-5-5` | 3.560 | Quy đổi ký tự | 0,10 / 0,50 | 0,114 | 9,41 | 218 | 9,58 | 10,65 | `null` |
| 2 | `qwen-flash` | 3.559 | Token API thật | 0,05 / 0,40 | 0,183 | 1,26 | 80 | 2,40 | 14,94 | `256000` |
| 3 | `gemini-3.1-flash-lite` | 3.559 | Token API thật | 0,25 / 1,50 | 0,510 | 10,11 | 335 | 10,34 | 12,29 | `null` |
| 4 | `gpt-5.6-luna` | 3.560 | 2.950 API + 610 quy đổi | 0,20 / 1,20 | 0,615 | 2,67 | 103 | 3,60 | 11,33 | `null` |
| 5 | `deepseek-v4-flash` | 3.554 | Token API thật | 0,30 / 1,20 | 1,926 | 21,82 | 116 | 25,30 | 54,24 | `null` |
| 6 | `chat-gemini-4-hydrogen` | 1.996 | Quy đổi ký tự | 1,50 / 7,50 | 2,368 | 11,00 | 172 | 11,23 | 13,63 | `null` |
| 7 | `chat-gpt-6.2-sol` | 1.996 | Quy đổi ký tự | 2,00 / 10,00 | 3,135 | 3,37 | 62 | 3,91 | 8,58 | `null` |
| 8 | `chat-claude-sonnet-5-5` | 1.996 | Quy đổi ký tự | 2,00 / 10,00 | 3,354 | 4,50 | 137 | 4,82 | 8,07 | `null` |
| 9 | `chat-gemini-4-neon` | 1.996 | Quy đổi ký tự *(giá Carbon)* | 4,00 / 20,00 | 7,592 | 24,99 | 103 | 25,38 | 30,06 | `null` |
| 10 | `chat-claude-opus-5-5` | 1.995 | Quy đổi ký tự | 4,00 / 20,00 | 8,159 | 15,42 | 112 | 15,83 | 20,63 | `null` |
| 11 | `chat-gemini-4-carbon` | 1.996 | Quy đổi ký tự | 4,00 / 20,00 | 8,730 | 33,25 | 59 | 34,02 | 44,46 | `null` |
| *(riêng)* | `chat-gpt-6.2-astra` | 1.083 | Quy đổi ký tự | 8,00 / 40,00 | 10,103 | 4,51 | 40 | 5,25 | 8,76 | `null` |
