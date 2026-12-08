# Báo cáo Huấn luyện Bộ đoán `v2` cho Router IRT (Đã chọn `C1` — `C1_no_form45_drop20`)

## 1. Thiết lập huấn luyện & Quy tắc chọn cấu hình

- **Dữ liệu huấn luyện**: chỉ lấy `split = train` gồm **3.560** câu gốc (`data/gateway/v1/requests.jsonl`, dùng lại embedding `data/router/v1/emb/A2_e5_small.npy`) + **3.560** câu viết lại đã bỏ dấu vân tay (`data/router/v2_rewrite/requests_rewritten.jsonl`, embedding lưu tại `data/router/v2/emb/A2_e5_small_rewritten.npy` kèm `A2_e5_small_rewritten.ids.json`) = **7.120** bản ghi train.
- **Chia fold chống rò**: giữ nguyên 5 fold `data/router/v1/folds_x.json` (`1.987` câu X chia 5 fold `StratifiedGroupKFold`, `1.573` câu Y ở train trừ câu trùng `group_id`, `seed = 42`). Bản viết lại **luôn nằm cùng fold** với bản gốc (cả outer 5-fold lẫn inner early-stopping split).
- **Nhãn IRT mới**: $b, a, \theta$ lấy từ GRM 3 bậc (`data/router/v2/irt_grm_params.json`, $b$ là ngưỡng đạt bậc 2; trong CV dùng 5 bản fit GRM 3 bậc chống rò `data/router/v2/irt_folds/fold_0..4.json`). Không dùng `data/router/v1/irt_params.json`.
- **Kiến trúc cố định**: `intfloat/multilingual-e5-small` (B1, 512 token) + `PCA-64` + `LightGBM` (`clf_g`, `reg_b`, `reg_a`) + hiệu chỉnh `isotonic`.
- **4 cấu hình đặc trưng đối chiếu trên 5-fold OOF**:
  - **`C0` (52 đặc trưng)**: đủ 52 đặc trưng như `v1_retrain` (`31` đặc trưng v1 + `21` `c4_*`), xóa ngẫu nhiên 20% metadata `c4_*` khi train.
  - **`C1` (45 đặc trưng)**: như `C0` nhưng bỏ 7 đặc trưng hình thức (`n_lines`, `n_paragraphs`, `first_para_chars`, `longest_block_chars`, `has_choices`, `n_choices`, `choices_chars`) và mọi `c3_*`, xóa 20% `c4_*` khi train.
  - **`C2` (24 đặc trưng)**: như `C1` và bỏ hẳn mọi `c4_*` (`meta.domain`/`meta.use_case`).
  - **`C3` (13 đặc trưng)**: chỉ `PCA-64` embedding + đặc trưng tools (`n_tools`, `tools_json_chars`, `n_tool_params_total`, `n_tool_params_max`, `n_tool_required_params_total`, `c1_*`) + `log_n_tokens`.
- **Tuân thủ quy tắc cấm**: **0** câu `split = test` (305 câu gốc + 305 câu viết lại) được chạm; không đụng `data/router/eval_natural/`; không ghi đè `v1_retrain` hay `data/router/v1/*`; không gọi API.

## 2. Kết quả 4 cấu hình (`C0`..`C3`) và `v1_retrain` trên 5-fold OOF (`1.987` câu X)

### 2.1. Bảng tổng hợp OOF tách riêng **Bản gốc** và **Bản viết lại**

| Tập OOF (`1.987` câu X) | Cấu hình | Số đặc trưng | Độ đúng nhóm | **Log-loss nhóm** | MAE($b$) | RMSE($b$) | MAE($a$) | RMSE($a$) | MAE($\log a$) | Cell LL | APGR |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Bản gốc | `v1_retrain` | 52 | 98.79% | 0.0473 | 1.0299 | 1.2725 | 0.1416 | 0.2029 | 0.1309 | 0.2723 | 0.8590 |
| Bản gốc | `v2 C0` | 52 | 97.84% | 0.0722 | 1.0386 | 1.2931 | 0.1390 | 0.1998 | 0.1286 | 0.2742 | 0.8612 |
| Bản gốc | **`v2 C1` *(CHỌN)*** | 45 | **97.94%** | **0.0756** | 1.0380 | 1.2882 | 0.1393 | 0.2005 | 0.1288 | 0.2741 | 0.8695 |
| Bản gốc | `v2 C2` | 24 | 92.20% | 0.2622 | 1.0549 | 1.3093 | 0.1403 | 0.2017 | 0.1297 | 0.2794 | 0.8591 |
| Bản gốc | `v2 C3` | 13 | 91.90% | 0.2805 | 1.0679 | 1.3232 | 0.1407 | 0.2018 | 0.1300 | 0.2805 | 0.8709 |
| **Bản viết lại** | `v1_retrain` | 52 | 85.71% | 0.5257 | 1.0740 | 1.3577 | 0.1420 | 0.2031 | 0.1312 | 0.2978 | 0.8472 |
| **Bản viết lại** | `v2 C0` | 52 | 96.93% | 0.1037 | 1.0254 | 1.2747 | 0.1384 | 0.1996 | 0.1281 | 0.2736 | 0.8593 |
| **Bản viết lại** | **`v2 C1` *(CHỌN)*** | 45 | **96.98%** | **0.1057** | 1.0345 | 1.2823 | 0.1390 | 0.2000 | 0.1286 | 0.2743 | 0.8568 |
| **Bản viết lại** | `v2 C2` | 24 | 91.09% | 0.3063 | 1.0470 | 1.2938 | 0.1397 | 0.2013 | 0.1292 | 0.2762 | 0.8596 |
| **Bản viết lại** | `v2 C3` | 13 | 90.79% | 0.3019 | 1.0621 | 1.3080 | 0.1405 | 0.2016 | 0.1299 | 0.2782 | 0.8645 |

*(Chú thích: sai số $b, a$ ở bảng trên đo thống nhất so với nhãn GRM 3 bậc `irt_grm_params.json`. Nếu đo `v1_retrain` so với chính nhãn 2PL cũ `irt_params.json`: trên bản gốc `MAE(b)=1.0288`, `RMSE(b)=1.2735`, `MAE(a)=0.1238`, `RMSE(a)=0.1821`; trên bản viết lại `MAE(b)=1.0723`, `RMSE(b)=1.3589`, `MAE(a)=0.1239`, `RMSE(a)=0.1823`.)*

### 2.2. Đối chiếu OOF khi **request không kèm metadata** (`domain='chung'`, `use_case='khong_ro'`)

| Tập OOF (không metadata) | Cấu hình | Số đặc trưng | Độ đúng nhóm | Log-loss nhóm | MAE($b$) | MAE($a$) | Cell LL | APGR |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Bản gốc (không meta) | `v1_retrain` | 52 | 86.46% | 0.4837 | 1.1237 | 0.1432 | 0.3111 | 0.8328 |
| Bản gốc (không meta) | `v2 C0` | 52 | 92.00% | 0.2522 | 1.0602 | 0.1402 | 0.2796 | 0.8683 |
| Bản gốc (không meta) | **`v2 C1`** | 45 | **91.24%** | **0.2876** | 1.0638 | 0.1403 | 0.2787 | 0.8653 |
| Bản gốc (không meta) | `v2 C2` | 24 | 92.20% | 0.2622 | 1.0549 | 0.1403 | 0.2794 | 0.8591 |
| Bản gốc (không meta) | `v2 C3` | 13 | 91.90% | 0.2805 | 1.0679 | 0.1407 | 0.2805 | 0.8709 |
| **Bản viết lại (không meta)** | `v1_retrain` | 52 | 68.09% | 1.3460 | 1.1152 | 0.1427 | 0.3171 | 0.8060 |
| **Bản viết lại (không meta)** | `v2 C0` | 52 | 91.60% | 0.3014 | 1.0433 | 0.1396 | 0.2762 | 0.8743 |
| **Bản viết lại (không meta)** | **`v2 C1`** | 45 | **90.09%** | **0.3254** | 1.0592 | 0.1399 | 0.2774 | 0.8557 |
| **Bản viết lại (không meta)** | `v2 C2` | 24 | 91.09% | 0.3063 | 1.0470 | 0.1397 | 0.2762 | 0.8596 |
| **Bản viết lại (không meta)** | `v2 C3` | 13 | 90.79% | 0.3019 | 1.0621 | 0.1405 | 0.2782 | 0.8645 |

### 2.3. Quyết định chọn cấu hình xuất bản `v2`

- **Quy tắc chọn**: `Log-loss nhóm OOF thấp nhất trên BẢN VIẾT LẠI (1.987 câu X); nếu chênh < 0,01 so với mức thấp nhất thì chọn cấu hình ít đặc trưng hơn. Không dùng eval_natural hay 305 câu test.`
- **Kết quả chọn**: **Chọn C1 (C1_no_form45_drop20, 45 đặc trưng): cấu hình có log-loss nhóm OOF thấp nhất trên bản viết lại là C0 (52 đặc trưng, 0.1037), nhưng C1 chỉ chênh +0.0019 < 0.01 (0.1057) và ít đặc trưng hơn (45 vs 52), đúng quy tắc chọn. Chi tiết 4 cấu hình: C0 (52 đặc trưng, GrpLL viết lại = 0.1037, Δ = +0.0000), C1 (45 đặc trưng, GrpLL viết lại = 0.1057, Δ = +0.0019), C2 (24 đặc trưng, GrpLL viết lại = 0.3063, Δ = +0.2025), C3 (13 đặc trưng, GrpLL viết lại = 0.3019, Δ = +0.1982).**
- **Số cây LightGBM bản cuối của `v2` (`C1`)** (trung vị 5 fold): `(n_est_g=108, n_est_b=59, n_est_a=44)` (so với `v1_retrain`: `(105, 71, 48)`).

## 3. Độ đúng nhóm theo từng nhóm hành vi trên OOF (`1.987` câu X)

### 3.1. Trên **Bản viết lại** (`1.987` câu X viết lại)

| Nhóm hành vi | Số câu X ($n$) | `v1_retrain` | `v2 C0` (52) | `v2 C1` (45) | `v2 C2` (24) | `v2 C3` (13) | $\Delta$ (`v2 chọn - v1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Biến đổi** | 241 | 100.00% | 100.00% | **99.17%** | 74.27% | 74.27% | `-0.83` đ% |
| **Hành động** | 387 | 100.00% | 100.00% | **100.00%** | 100.00% | 100.00% | `+0.00` đ% |
| **Kiến thức** | 226 | 50.88% | 97.35% | **98.67%** | 94.69% | 92.92% | `+47.79` đ% |
| **Suy luận** | 266 | 49.25% | 97.74% | **97.74%** | 93.23% | 92.11% | `+48.50` đ% |
| **Sáng tạo** | 388 | 97.42% | 95.36% | **94.59%** | 91.49% | 91.75% | `-2.84` đ% |
| **Đọc** | 479 | 94.15% | 93.53% | **94.15%** | 89.14% | 89.14% | `+0.00` đ% |
| **Tổng (`1.987` câu)** | **1987** | **85.71%** | 96.93% | **96.98%** | 91.09% | 90.79% | **`+11.27` đ%** |

### 3.2. Trên **Bản gốc** (`1.987` câu X gốc)

| Nhóm hành vi | Số câu X ($n$) | `v1_retrain` | `v2 C0` (52) | `v2 C1` (45) | `v2 C2` (24) | `v2 C3` (13) | $\Delta$ (`v2 chọn - v1`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Biến đổi** | 241 | 100.00% | 99.59% | **100.00%** | 76.35% | 76.76% | `+0.00` đ% |
| **Hành động** | 387 | 100.00% | 100.00% | **100.00%** | 100.00% | 100.00% | `+0.00` đ% |
| **Kiến thức** | 226 | 98.67% | 98.23% | **98.23%** | 96.02% | 93.81% | `-0.44` đ% |
| **Suy luận** | 266 | 99.25% | 98.87% | **99.25%** | 94.74% | 93.98% | `+0.00` đ% |
| **Sáng tạo** | 388 | 98.45% | 94.85% | **94.59%** | 90.72% | 91.24% | `-3.87` đ% |
| **Đọc** | 479 | 97.29% | 96.87% | **97.08%** | 91.86% | 91.44% | `-0.21` đ% |
| **Tổng (`1.987` câu)** | **1987** | **98.79%** | 97.84% | **97.94%** | 92.20% | 91.90% | **`-0.86` đ%** |

## 4. Top 15 đặc trưng quan trọng của `v2` (`C1`) so với `v1_retrain`

### 4.1. Cơ cấu tổng `% gain` theo khối đầu vào

| Đầu LightGBM | Phiên bản | 64 chiều PCA Embedding | Đặc trưng số / tools | Đặc trưng metadata `C4` |
|---|---|---:|---:|---:|
| Đoán nhóm (`clf_g`) | `v1_retrain` (52 đặc trưng) | 20.81% | 35.75% | 43.44% |
| Đoán nhóm (`clf_g`) | **`v2 C1` (45 đặc trưng)** | **33.94%** | **33.89%** | **32.17%** |
| Đoán độ khó $b$ (`reg_b`) | `v1_retrain` (52 đặc trưng) | 65.83% | 22.84% | 11.33% |
| Đoán độ khó $b$ (`reg_b`) | **`v2 C1` (45 đặc trưng)** | **69.40%** | **24.67%** | **5.93%** |
| Đoán $\log a$ (`reg_a`) | `v1_retrain` (52 đặc trưng) | 78.54% | 17.42% | 4.04% |
| Đoán $\log a$ (`reg_a`) | **`v2 C1` (45 đặc trưng)** | **83.17%** | **13.78%** | **3.06%** |

### 4.2. Top 15 đặc trưng của `v2` (`C1`) ở Mô hình đoán nhóm `clf_g` so với `v1_retrain`

| Hạng `v2` | Đặc trưng | `% Gain` (`v2`) | `Split` (`v2`) | Hạng ở `v1_retrain` | `% Gain` (`v1_retrain`) | `Split` (`v1_retrain`) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `n_tools` | **15.88%** | 177 | #1 | 13.52% | 197 |
| 2 | `c4_uc_rag_qa` | **7.95%** | 208 | #3 | 9.89% | 234 |
| 3 | `emb_pca2` | **7.22%** | 908 | #2 | 10.10% | 985 |
| 4 | `c4_uc_drafting` | **6.57%** | 150 | #5 | 8.94% | 151 |
| 5 | `c4_uc_knowledge_qa` | **5.95%** | 226 | #4 | 9.74% | 466 |
| 6 | `n_json_braces` | **4.25%** | 116 | #6 | 5.97% | 174 |
| 7 | `emb_pca5` | **3.55%** | 554 | #14 | 1.67% | 756 |
| 8 | `c4_uc_calculation` | **3.54%** | 117 | #9 | 4.18% | 177 |
| 9 | `emb_pca3` | **3.36%** | 772 | #25 | 0.41% | 532 |
| 10 | `emb_pca10` | **3.04%** | 644 | #39 | 0.21% | 357 |
| 11 | `emb_pca0` | **2.74%** | 719 | #21 | 0.70% | 477 |
| 12 | `c4_uc_translation` | **2.53%** | 139 | #8 | 4.39% | 99 |
| 13 | `tools_json_chars` | **2.29%** | 45 | #7 | 4.45% | 65 |
| 14 | `emb_pca1` | **2.15%** | 668 | #17 | 1.20% | 410 |
| 15 | `n_code_fences` | **2.11%** | 145 | #22 | 0.70% | 79 |

### 4.3. Top 15 đặc trưng của `v2` (`C1`) ở Mô hình đoán độ khó `reg_b` so với `v1_retrain`

| Hạng `v2` | Đặc trưng | `% Gain` (`v2`) | `Split` (`v2`) | Hạng ở `v1_retrain` | `% Gain` (`v1_retrain`) | `Split` (`v1_retrain`) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `emb_pca1` | **16.70%** | 51 | #1 | 11.36% | 57 |
| 2 | `vi_diacritic_ratio` | **4.84%** | 35 | #3 | 4.40% | 34 |
| 3 | `log_n_tokens` | **4.46%** | 33 | #59 | 0.47% | 13 |
| 4 | `emb_pca12` | **3.86%** | 45 | #26 | 1.02% | 28 |
| 5 | `emb_pca2` | **3.29%** | 51 | #8 | 2.76% | 55 |
| 6 | `c4_uc_knowledge_qa` | **3.21%** | 22 | #2 | 7.92% | 38 |
| 7 | `n_words` | **2.67%** | 43 | #85 | 0.21% | 9 |
| 8 | `emb_pca0` | **2.36%** | 44 | #5 | 3.87% | 57 |
| 9 | `punct_ratio` | **1.99%** | 23 | #9 | 2.42% | 29 |
| 10 | `log_q_n_tokens` | **1.98%** | 10 | #64 | 0.44% | 8 |
| 11 | `emb_pca18` | **1.86%** | 33 | #44 | 0.66% | 24 |
| 12 | `emb_pca5` | **1.72%** | 46 | #18 | 1.33% | 38 |
| 13 | `emb_pca48` | **1.63%** | 37 | #49 | 0.59% | 26 |
| 14 | `emb_pca8` | **1.54%** | 31 | #14 | 1.53% | 39 |
| 15 | `emb_pca15` | **1.44%** | 25 | #16 | 1.50% | 50 |

### 4.4. Top 15 đặc trưng của `v2` (`C1`) ở Mô hình đoán độ phân biệt `reg_a` so với `v1_retrain`

| Hạng `v2` | Đặc trưng | `% Gain` (`v2`) | `Split` (`v2`) | Hạng ở `v1_retrain` | `% Gain` (`v1_retrain`) | `Split` (`v1_retrain`) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | `emb_pca2` | **6.33%** | 32 | #7 | 2.24% | 26 |
| 2 | `emb_pca0` | **3.09%** | 39 | #2 | 3.21% | 33 |
| 3 | `emb_pca4` | **2.78%** | 32 | #5 | 2.78% | 33 |
| 4 | `emb_pca3` | **2.76%** | 32 | #17 | 1.60% | 22 |
| 5 | `emb_pca6` | **2.63%** | 29 | #29 | 1.20% | 16 |
| 6 | `emb_pca14` | **2.60%** | 28 | #54 | 0.80% | 15 |
| 7 | `emb_pca1` | **2.43%** | 26 | #1 | 6.37% | 49 |
| 8 | `req_n_chars` | **2.34%** | 24 | #4 | 3.00% | 26 |
| 9 | `digit_ratio` | **2.30%** | 28 | #30 | 1.20% | 16 |
| 10 | `emb_pca28` | **2.03%** | 23 | #36 | 1.09% | 18 |
| 11 | `emb_pca17` | **1.89%** | 31 | #83 | 0.30% | 5 |
| 12 | `emb_pca49` | **1.88%** | 25 | #14 | 1.73% | 26 |
| 13 | `emb_pca61` | **1.83%** | 27 | #69 | 0.58% | 10 |
| 14 | `emb_pca22` | **1.73%** | 28 | #25 | 1.30% | 24 |
| 15 | `emb_pca30` | **1.69%** | 21 | #22 | 1.40% | 19 |

## 5. Thời gian chạy & Đường dẫn đầu ra

| Bước | Script | Thời gian (giây) | Ghi chú |
|---|---|---:|---|
| 1. Chuẩn bị fold, fit 5 GRM fold & trích đặc trưng | `scripts/router/v2/step3_prepare.py` | `63.29s` | 7.120 bản ghi train, 5 fold GRM 3 bậc chống rò |
| 2. Tính embedding `e5-small` B1 bản viết lại | `scripts/router/v2/step3_embed.py` | `1092.36s` | `A2_e5_small_rewritten.npy` (3.560×384), RAM đỉnh `706.6 MB`; gốc dùng lại v1 |
| 3. Chạy 5-fold OOF cho 4 cấu hình `C0`..`C3` & chọn `C1` | `scripts/router/v2/step3_experiments.py` | `519.84s` | Tách điểm bản gốc & bản viết lại |
| 4. Train bản cuối `C1` (7.120 dòng) & đóng gói `v2` | `scripts/router/v2/step3_export_model.py` | `13.07s` | Xuất `E:\Work_Space\irt-router\artifacts\predictor\v2\` |
| 5. Tái tạo OOF `v1_retrain`, kiểm chứng gói & xuất báo cáo | `scripts/router/v2/report_train_v2.py` | `45.50s` | Đối chiếu khớp OOF `v1_retrain` `< 1e-5` |
| **Tổng cộng** | | **`1734.06s` (`28.90` phút)** | 1 tiến trình torch mỗi lúc, `OMP_NUM_THREADS=1` |

- **Gói mô hình đầu ra**: `E:\Work_Space\irt-router\artifacts\predictor\v2\` (`C1_no_form45_drop20`, `45` đặc trưng + `64` PCA = `109` chiều đầu vào LightGBM; gồm `calibrator.json, config.json, feature_scaler.json, irt_grm_params.json, irt_params.json, lgbm_bundle.pkl, predictor_chosen.json`).
