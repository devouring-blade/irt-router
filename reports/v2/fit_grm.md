# Báo cáo Fit IRT theo điểm 3 bậc — Graded Response Model (`fit_grm`)

## 1. Thiết lập chạy & Thời gian / Số lượng ô

- **Tập dữ liệu**: `split='train'` (**3560** câu) từ `data/gateway/v1/requests.jsonl` và `data/gateway/v1/cell_scores.jsonl`. Tuyệt đối **không dùng 305 câu `test`** (bỏ qua ngay toàn bộ 3660 ô `test` khi đọc).
- **Bậc điểm 3 mức (`bucket` ∈ `{0, 1, 2}` đọc trực tiếp từ `cell_scores.jsonl`)**:
  - `llm_judge`, `ifeval`: `0–4 → 0`, `5–6 → 1`, `7–10 → 2` (bỏ mốc 9 phụ thuộc giám khảo).
  - `code_tests`, `json_schema`, `tool_call`: `< 5 → 0`, `5 đến < 10 → 1`, `đúng 10 → 2`.
  - `mcq`, `exact_match`, `sql_exec`: `0 → 0`, `10 → 2`.
  - Bậc `2` = "đạt": trên tập `train`, `bucket == 2` khớp `pass` cũ ở **31735 / 31763** ô thật.
- **Mô hình GRM 3 bậc (ngưỡng dùng chung theo `eval.grading`)**:
  - 5 cách chấm đa bậc (`code_tests`, `ifeval`, `json_schema`, `llm_judge`, `tool_call`): $P(\text{bậc} \ge 1 \mid m, i) = \sigma\!\left(a_i(\theta_{m, g(i)} - b_i - d_{t(i), 1})\right)$ với $d_{t, 1} < 0$; $P(\text{bậc} \ge 2 \mid m, i) = \sigma\!\left(a_i(\theta_{m, g(i)} - b_i)\right)$ (cố định $d_{t, 2} = 0$ để $b_i$ giữ nguyên ý nghĩa "mức đạt"; bỏ hẳn $d_{t, 3}$).
  - 3 cách chấm nhị phân (`mcq`, `exact_match`, `sql_exec`): rút về **2PL** một ngưỡng $b_i$ ($P(\text{bậc}=2) = \sigma(a_i(\theta_{m, g(i)} - b_i))$, $P(\text{bậc}=0) = 1 - P(\text{bậc}=2)$).
  - Cấu trúc năng lực và prior giữ nguyên: $\theta_{m, g} = \theta_{\text{chung}}[m] + \delta[m, g]$; $\theta_{\text{chung}} \sim \mathcal{N}(0, 1)$, $\delta \sim \mathcal{N}(0, 0.5^2)$, $\log a \sim \mathcal{N}(0, 0.5^2)$, $b \sim \mathcal{N}(0, 2^2)$, $d_{t, 1} \sim \mathcal{N}(0, 2^2)$.
- **`a_mode`**: `item` (kế thừa từ `data/router/v1/irt_fit_analysis.json`, không chia fold, không CV).
- **Điền câu dễ bậc 2** (chỉ trên `train`, trong bộ nhớ khi fit): **2324 / 3560** câu train có cả 5 model yếu đều có ô thật và đều đạt **bậc 2** (2PL cũ theo `pass=True`: 2331 câu). Kiểm chứng trên 5320 ô thật của 7 model mạnh tại nhóm câu dễ bậc 2: **5303/5320 (99.68%) đạt bậc 2**.
- **Số lượng ô & Thời gian chạy**: tổng **42711** ô đưa vào fit = **31763** ô thật + **10948** ô điền (còn trống **9** ô / 42720). Hàm mục tiêu MAP = `6206.11`, thời gian fit L-BFGS = `7.20s`, **tổng thời gian chạy = `10.07s`**, `seed = 42`, `B = 0`.

## 2. Hệ số tương quan Pearson với 2PL cũ (`data/router/v1/irt_params.json`)

| Tham số | GRM 3 bậc mới vs 2PL cũ | GRM 4 bậc cũ vs 2PL cũ | Ghi chú |
|---|---:|---:|---|
| $\theta_{\text{chung}}$ (12 model) | **`0.9999`** | `0.9616` | Năng lực nền của model |
| $\theta_{m, g}$ (72 ô model × nhóm) | **`0.9981`** | `0.9068` | Năng lực theo 6 nhóm hành vi |
| $b_i$ (3.560 câu train) | **`0.9946`** | `0.8956` | Độ khó "mức đạt" (bậc 2) |
| $a_i$ (3.560 câu train) | **`0.8396`** | `0.5892` | Độ phân biệt câu hỏi |
| $\log a_i$ (3.560 câu train) | **`0.8380`** | `0.6173` | Log độ phân biệt |

## 3. Đối chiếu $\theta$ giữa 2PL cũ, GRM 4 bậc và GRM 3 bậc mới

- *Ghi chú SE*: lần chạy này đặt `B = 0` nên cột GRM ghi ước lượng điểm; cột 2PL cũ giữ kèm `± SE` (`B = 100`) từ `data/router/v1/irt_params.json`.

### 3.1. Bảng $\theta_{\text{chung}}$ của 12 model

| Model | 2PL cũ (`irt_params.json`) | GRM 4 bậc (`irt_grm_params_4bac.json`) | GRM 3 bậc mới | $\Delta$ (3 bậc − 2PL) | $\Delta$ (3 bậc − 4 bậc) |
|---|---:|---:|---:|---:|---:|
| `qwen-flash` | 1.14 ± 0.05 | 1.44 | **1.13** | `-0.01` | `-0.32` |
| `gemini-3.1-flash-lite` | 1.92 ± 0.06 | 2.34 | **1.95** | `+0.03` | `-0.39` |
| `chat-claude-haiku-5-5` | 2.61 ± 0.07 | 2.85 | **2.62** | `+0.01` | `-0.23` |
| `gpt-5.6-luna` | 3.00 ± 0.07 | 3.29 | **2.98** | `-0.02` | `-0.31` |
| `deepseek-v4-flash` | 3.14 ± 0.08 | 3.47 | **3.11** | `-0.04` | `-0.36` |
| `chat-claude-sonnet-5-5` | 3.96 ± 0.09 | 4.24 | **3.92** | `-0.03` | `-0.32` |
| `chat-gpt-6.2-astra` | 4.28 ± 0.10 | 3.89 | **4.23** | `-0.05` | `+0.34` |
| `chat-gemini-4-hydrogen` | 4.33 ± 0.10 | 3.98 | **4.30** | `-0.03` | `+0.32` |
| `chat-gpt-6.2-sol` | 4.48 ± 0.10 | 4.28 | **4.42** | `-0.06` | `+0.13` |
| `chat-claude-opus-5-5` | 4.60 ± 0.11 | 4.86 | **4.57** | `-0.03` | `-0.30` |
| `chat-gemini-4-neon` | 4.78 ± 0.11 | 4.26 | **4.74** | `-0.04` | `+0.48` |
| `chat-gemini-4-carbon` | 4.81 ± 0.12 | 4.20 | **4.75** | `-0.07` | `+0.55` |

### 3.2. Bảng $\theta$ nhóm **Sáng tạo** của họ Gemini 4 và Claude 5.5

| Model | 2PL cũ (`irt_params.json`) | GRM 4 bậc (`irt_grm_params_4bac.json`) | GRM 3 bậc mới | $\Delta$ (3 bậc − 2PL) | $\Delta$ (3 bậc − 4 bậc) |
|---|---:|---:|---:|---:|---:|
| `chat-gemini-4-carbon` | 4.78 ± 0.22 | 2.84 | **4.46** | `-0.32` | `+1.62` |
| `chat-gemini-4-neon` | 4.69 ± 0.22 | 2.97 | **4.43** | `-0.26` | `+1.46` |
| `chat-gemini-4-hydrogen` | 3.62 ± 0.18 | 2.49 | **3.48** | `-0.14` | `+0.99` |
| `chat-claude-opus-5-5` | 4.45 ± 0.19 | 4.66 | **4.19** | `-0.26` | `-0.47` |
| `chat-claude-sonnet-5-5` | 3.61 ± 0.18 | 3.85 | **3.42** | `-0.20` | `-0.43` |

### 3.3. $\theta$ 6 nhóm hành vi của toàn bộ 12 model (GRM 3 bậc mới vs 2PL cũ)

| Model | Bản fit | Biến đổi | Hành động | Kiến thức | Suy luận | Sáng tạo | Đọc |
|---|---|---:|---:|---:|---:|---:|---:|
| `qwen-flash` | **GRM 3 bậc** | **0.93** | **1.52** | **0.88** | **0.81** | **1.38** | **1.54** |
| `qwen-flash` | *2PL cũ* | 0.99 ± 0.11 | 1.55 ± 0.11 | 0.87 ± 0.13 | 0.82 ± 0.10 | 1.29 ± 0.12 | 1.60 ± 0.10 |
| `gemini-3.1-flash-lite` | **GRM 3 bậc** | **2.73** | **1.30** | **1.78** | **1.03** | **2.18** | **3.17** |
| `gemini-3.1-flash-lite` | *2PL cũ* | 2.73 ± 0.16 | 1.30 ± 0.10 | 1.78 ± 0.16 | 1.04 ± 0.11 | 2.09 ± 0.15 | 3.09 ± 0.15 |
| `chat-claude-haiku-5-5` | **GRM 3 bậc** | **3.95** | **3.93** | **1.11** | **2.78** | **1.68** | **2.92** |
| `chat-claude-haiku-5-5` | *2PL cũ* | 3.92 ± 0.17 | 3.96 ± 0.18 | 1.12 ± 0.14 | 2.79 ± 0.18 | 1.56 ± 0.12 | 2.96 ± 0.16 |
| `gpt-5.6-luna` | **GRM 3 bậc** | **3.69** | **3.25** | **2.31** | **3.02** | **2.80** | **3.55** |
| `gpt-5.6-luna` | *2PL cũ* | 3.70 ± 0.17 | 3.30 ± 0.16 | 2.31 ± 0.15 | 3.02 ± 0.17 | 2.93 ± 0.17 | 3.50 ± 0.17 |
| `deepseek-v4-flash` | **GRM 3 bậc** | **3.54** | **2.82** | **2.18** | **3.76** | **3.10** | **4.01** |
| `deepseek-v4-flash` | *2PL cũ* | 3.49 ± 0.21 | 2.86 ± 0.14 | 2.20 ± 0.17 | 3.78 ± 0.17 | 3.33 ± 0.17 | 3.99 ± 0.18 |
| `chat-claude-sonnet-5-5` | **GRM 3 bậc** | **4.85** | **4.39** | **2.87** | **4.43** | **3.42** | **4.56** |
| `chat-claude-sonnet-5-5` | *2PL cũ* | 4.84 ± 0.11 | 4.38 ± 0.21 | 2.86 ± 0.16 | 4.45 ± 0.23 | 3.61 ± 0.18 | 4.57 ± 0.19 |
| `chat-gpt-6.2-astra` | **GRM 3 bậc** | **4.87** | **4.14** | **3.62** | **4.73** | **3.98** | **5.10** |
| `chat-gpt-6.2-astra` | *2PL cũ* | 4.90 ± 0.14 | 4.23 ± 0.17 | 3.63 ± 0.18 | 4.75 ± 0.20 | 4.16 ± 0.23 | 5.07 ± 0.15 |
| `chat-gemini-4-hydrogen` | **GRM 3 bậc** | **4.71** | **4.91** | **3.91** | **4.59** | **3.48** | **5.27** |
| `chat-gemini-4-hydrogen` | *2PL cũ* | 4.76 ± 0.18 | 4.93 ± 0.23 | 3.94 ± 0.21 | 4.60 ± 0.19 | 3.62 ± 0.18 | 5.22 ± 0.15 |
| `chat-gpt-6.2-sol` | **GRM 3 bậc** | **4.86** | **4.31** | **3.65** | **4.95** | **4.73** | **5.11** |
| `chat-gpt-6.2-sol` | *2PL cũ* | 4.89 ± 0.18 | 4.38 ± 0.22 | 3.69 ± 0.19 | 4.98 ± 0.20 | 4.99 ± 0.20 | 5.05 ± 0.19 |
| `chat-claude-opus-5-5` | **GRM 3 bậc** | **5.29** | **4.68** | **3.98** | **4.85** | **4.19** | **5.55** |
| `chat-claude-opus-5-5` | *2PL cũ* | 5.28 ± 0.08 | 4.65 ± 0.23 | 4.00 ± 0.20 | 4.87 ± 0.21 | 4.45 ± 0.19 | 5.50 ± 0.12 |
| `chat-gemini-4-neon` | **GRM 3 bậc** | **5.15** | **5.31** | **4.12** | **5.07** | **4.43** | **5.55** |
| `chat-gemini-4-neon` | *2PL cũ* | 5.16 ± 0.20 | 5.31 ± 0.19 | 4.14 ± 0.21 | 5.09 ± 0.22 | 4.69 ± 0.22 | 5.47 ± 0.15 |
| `chat-gemini-4-carbon` | **GRM 3 bậc** | **5.03** | **5.23** | **4.31** | **5.01** | **4.46** | **5.64** |
| `chat-gemini-4-carbon` | *2PL cũ* | 5.08 ± 0.20 | 5.25 ± 0.21 | 4.33 ± 0.20 | 5.04 ± 0.19 | 4.78 ± 0.22 | 5.61 ± 0.13 |

## 4. Ngưỡng $d[t, 1]$ theo từng cách chấm (`eval.grading`)

| Cách chấm (`grading`) | Chế độ | Số câu train | Bậc 0 (ô thật) | Bậc 1 (ô thật) | Bậc 2 (ô thật) | $d[t, 1]$ (`bậc ≥ 1`) | $d[t, 2]$ (`bậc ≥ 2`) | $d[t, 1]$ bản 4 bậc cũ |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `code_tests` | GRM 3 bậc | 73 | 5 | 4 | 503 | **`-0.8356`** | `0.0000` | `-0.2925` |
| `ifeval` | GRM 3 bậc | 212 | 143 | 71 | 1651 | **`-0.6173`** | `0.0000` | `-0.6149` |
| `json_schema` | GRM 3 bậc | 293 | 25 | 99 | 2356 | **`-2.1105`** | `0.0000` | `-0.1369` |
| `llm_judge` | GRM 3 bậc | 1170 | 254 | 575 | 10114 | **`-1.7269`** | `0.0000` | `-1.6332` |
| `tool_call` | GRM 3 bậc | 560 | 348 | 58 | 5103 | **`-0.2763`** | `0.0000` | `-0.1831` |
| `exact_match` | Rút về 2PL (`bậc = 2`) | 530 | 1042 | 0 | 3998 | — (`0.0000`) | `0.0000` | — (`0.0000`) |
| `mcq` | Rút về 2PL (`bậc = 2`) | 676 | 303 | 0 | 4573 | — (`0.0000`) | `0.0000` | — (`0.0000`) |
| `sql_exec` | Rút về 2PL (`bậc = 2`) | 46 | 135 | 0 | 403 | — (`0.0000`) | `0.0000` | — (`0.0000`) |

## 5. Kiểm tra $b_i$ các câu `json_schema` và Top 20 câu biến động so với 2PL cũ

### 5.1. Độ khó $b_i$ của `biendoi_0197`, `biendoi_0188`, `biendoi_0172`, `biendoi_0291`

| `item_id` | `grading` | Ô thật `[b0,b1,b2]` | `pass` cũ | $b$ 2PL cũ | $b$ GRM 4 bậc | $b$ GRM 3 bậc mới | $\Delta b$ (3 bậc − 2PL) |
|---|---|---|---:|---:|---:|---:|---:|
| `biendoi_0197` | `json_schema` | 12 `[0,6,6]` | 6/12 | `+3.741` | `-0.680` | **`+3.511`** | `-0.230` |
| `biendoi_0188` | `json_schema` | 12 `[0,5,7]` | 7/12 | `+2.815` | `-0.680` | **`+3.064`** | `+0.249` |
| `biendoi_0172` | `json_schema` | 12 `[0,3,9]` | 9/12 | `+2.778` | `-0.680` | **`+2.583`** | `-0.195` |
| `biendoi_0291` | `json_schema` | 12 `[0,2,10]` | 10/12 | `+1.682` | `-0.680` | **`+1.650`** | `-0.032` |

- Trung bình trên 3.560 câu train: $a$ đổi từ `1.1365` (2PL) sang `1.1381` ($\text{SD}(\Delta a) = 0.0870$); $b$ đổi từ `-0.0484` (2PL) sang `-0.0480` ($\text{SD}(\Delta b) = 0.1302$).

### 5.2. Top 20 câu biến động mạnh nhất (chuẩn hóa theo $\max(|\Delta a|/\text{SD}_{\Delta a}, |\Delta b|/\text{SD}_{\Delta b})$)

| # | `item_id` | Nhóm | `grading` | Ô thật `[b0,b1,b2]` | `pass` cũ | $a_{\text{2PL}} \to a_{\text{3bậc}}$ ($\Delta a$) | $b_{\text{2PL}} \to b_{\text{3bậc}}$ ($\Delta b$) | Nguyên nhân |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | `sangtao_0115` | Sáng tạo | `ifeval` | 12 `[9,0,3]` | 10/12 | `0.787 → 0.626` (`-0.161`) | `+0.804 → +4.519` (`+3.715`) | 7 ô lệch pass vs bậc=2 |
| 2 | `sangtao_0013` | Sáng tạo | `ifeval` | 12 `[4,0,8]` | 12/12 | `1.171 → 0.709` (`-0.462`) | `-0.895 → +2.007` (`+2.901`) | 4 ô lệch pass vs bậc=2 |
| 3 | `sangtao_0059` | Sáng tạo | `ifeval` | 12 `[4,0,8]` | 12/12 | `1.171 → 0.583` (`-0.588`) | `-0.895 → +1.701` (`+2.596`) | 4 ô lệch pass vs bậc=2 |
| 4 | `sangtao_2089` | Sáng tạo | `ifeval` | 12 `[5,0,7]` | 9/12 | `0.724 → 0.900` (`+0.175`) | `+1.349 → +2.797` (`+1.448`) | 2 ô lệch pass vs bậc=2 |
| 5 | `sangtao_0799` | Sáng tạo | `llm_judge` | 12 `[2,8,2]` | 1/12 | `0.995 → 1.241` (`+0.246`) | `+5.284 → +4.047` (`-1.237`) | 1 ô lệch pass vs bậc=2; tách 8 ô trượt thành bậc 1 (gần đạt) |
| 6 | `sangtao_2211` | Sáng tạo | `llm_judge` | 12 `[3,7,2]` | 2/12 | `1.399 → 2.224` (`+0.825`) | `+4.752 → +4.312` (`-0.439`) | tách 7 ô trượt thành bậc 1 (gần đạt) |
| 7 | `hanhdong_0071` | Hành động | `tool_call` | 12 `[0,6,6]` | 6/12 | `1.117 → 1.214` (`+0.097`) | `+3.626 → +2.654` (`-0.972`) | tách 6 ô trượt thành bậc 1 (gần đạt) |
| 8 | `sangtao_0100` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `1.171 → 0.819` (`-0.351`) | `-0.895 → +0.029` (`+0.923`) | 1 ô lệch pass vs bậc=2 |
| 9 | `sangtao_2120` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `1.171 → 0.819` (`-0.351`) | `-0.895 → +0.029` (`+0.923`) | 1 ô lệch pass vs bậc=2 |
| 10 | `hanhdong_0021` | Hành động | `tool_call` | 12 `[7,1,4]` | 4/12 | `1.476 → 0.887` (`-0.589`) | `+4.447 → +4.057` (`-0.390`) | tách 1 ô trượt thành bậc 1 (gần đạt) |
| 11 | `sangtao_0077` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `1.171 → 0.790` (`-0.381`) | `-0.895 → -0.044` (`+0.850`) | 1 ô lệch pass vs bậc=2 |
| 12 | `sangtao_0120` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `1.171 → 0.790` (`-0.381`) | `-0.895 → -0.044` (`+0.850`) | 1 ô lệch pass vs bậc=2 |
| 13 | `sangtao_2123` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `1.171 → 0.790` (`-0.381`) | `-0.895 → -0.044` (`+0.850`) | 1 ô lệch pass vs bậc=2 |
| 14 | `kienthuc_0003` | Kiến thức | `llm_judge` | 12 `[5,6,1]` | 0/12 | `1.524 → 1.021` (`-0.503`) | `+5.218 → +4.371` (`-0.847`) | 1 ô lệch pass vs bậc=2; tách 6 ô trượt thành bậc 1 (gần đạt) |
| 15 | `sangtao_0148` | Sáng tạo | `ifeval` | 12 `[2,3,7]` | 7/12 | `1.317 → 1.881` (`+0.565`) | `+2.920 → +2.799` (`-0.121`) | tách 3 ô trượt thành bậc 1 (gần đạt) |
| 16 | `sangtao_2258` | Sáng tạo | `llm_judge` | 12 `[0,9,3]` | 3/12 | `1.281 → 1.583` (`+0.301`) | `+4.378 → +3.534` (`-0.843`) | tách 9 ô trượt thành bậc 1 (gần đạt) |
| 17 | `sangtao_0675` | Sáng tạo | `llm_judge` | 12 `[2,0,10]` | 10/12 | `1.401 → 0.846` (`-0.555`) | `+1.514 → +1.257` (`-0.257`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 18 | `sangtao_0631` | Sáng tạo | `llm_judge` | 12 `[1,9,2]` | 2/12 | `1.289 → 1.749` (`+0.461`) | `+4.763 → +3.937` (`-0.826`) | tách 9 ô trượt thành bậc 1 (gần đạt) |
| 19 | `sangtao_2295` | Sáng tạo | `llm_judge` | 12 `[1,5,6]` | 6/12 | `1.599 → 2.122` (`+0.524`) | `+3.385 → +3.221` (`-0.163`) | tách 5 ô trượt thành bậc 1 (gần đạt) |
| 20 | `doc_0930` | Đọc | `llm_judge` | 12 `[3,0,9]` | 9/12 | `1.206 → 0.683` (`-0.523`) | `+2.725 → +2.357` (`-0.368`) | dịch nhẹ thang θ / ngưỡng d[t,1] |

### 5.3. Top 20 câu có $|\Delta b_i|$ lớn nhất so với 2PL cũ

| # | `item_id` | Nhóm | `grading` | Ô thật `[b0,b1,b2]` | `pass` cũ | $b_{\text{2PL}} \to b_{\text{3bậc}}$ ($\Delta b$) | $a_{\text{2PL}} \to a_{\text{3bậc}}$ ($\Delta a$) | Nguyên nhân |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | `sangtao_0115` | Sáng tạo | `ifeval` | 12 `[9,0,3]` | 10/12 | `+0.804 → +4.519` (`+3.715`) | `0.787 → 0.626` (`-0.161`) | 7 ô lệch pass vs bậc=2 |
| 2 | `sangtao_0013` | Sáng tạo | `ifeval` | 12 `[4,0,8]` | 12/12 | `-0.895 → +2.007` (`+2.901`) | `1.171 → 0.709` (`-0.462`) | 4 ô lệch pass vs bậc=2 |
| 3 | `sangtao_0059` | Sáng tạo | `ifeval` | 12 `[4,0,8]` | 12/12 | `-0.895 → +1.701` (`+2.596`) | `1.171 → 0.583` (`-0.588`) | 4 ô lệch pass vs bậc=2 |
| 4 | `sangtao_2089` | Sáng tạo | `ifeval` | 12 `[5,0,7]` | 9/12 | `+1.349 → +2.797` (`+1.448`) | `0.724 → 0.900` (`+0.175`) | 2 ô lệch pass vs bậc=2 |
| 5 | `sangtao_0799` | Sáng tạo | `llm_judge` | 12 `[2,8,2]` | 1/12 | `+5.284 → +4.047` (`-1.237`) | `0.995 → 1.241` (`+0.246`) | 1 ô lệch pass vs bậc=2; tách 8 ô trượt thành bậc 1 (gần đạt) |
| 6 | `hanhdong_0071` | Hành động | `tool_call` | 12 `[0,6,6]` | 6/12 | `+3.626 → +2.654` (`-0.972`) | `1.117 → 1.214` (`+0.097`) | tách 6 ô trượt thành bậc 1 (gần đạt) |
| 7 | `sangtao_0100` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `-0.895 → +0.029` (`+0.923`) | `1.171 → 0.819` (`-0.351`) | 1 ô lệch pass vs bậc=2 |
| 8 | `sangtao_2120` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `-0.895 → +0.029` (`+0.923`) | `1.171 → 0.819` (`-0.351`) | 1 ô lệch pass vs bậc=2 |
| 9 | `sangtao_0077` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `-0.895 → -0.044` (`+0.850`) | `1.171 → 0.790` (`-0.381`) | 1 ô lệch pass vs bậc=2 |
| 10 | `sangtao_0120` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `-0.895 → -0.044` (`+0.850`) | `1.171 → 0.790` (`-0.381`) | 1 ô lệch pass vs bậc=2 |
| 11 | `sangtao_2123` | Sáng tạo | `ifeval` | 12 `[1,0,11]` | 12/12 | `-0.895 → -0.044` (`+0.850`) | `1.171 → 0.790` (`-0.381`) | 1 ô lệch pass vs bậc=2 |
| 12 | `kienthuc_0003` | Kiến thức | `llm_judge` | 12 `[5,6,1]` | 0/12 | `+5.218 → +4.371` (`-0.847`) | `1.524 → 1.021` (`-0.503`) | 1 ô lệch pass vs bậc=2; tách 6 ô trượt thành bậc 1 (gần đạt) |
| 13 | `sangtao_2258` | Sáng tạo | `llm_judge` | 12 `[0,9,3]` | 3/12 | `+4.378 → +3.534` (`-0.843`) | `1.281 → 1.583` (`+0.301`) | tách 9 ô trượt thành bậc 1 (gần đạt) |
| 14 | `sangtao_0631` | Sáng tạo | `llm_judge` | 12 `[1,9,2]` | 2/12 | `+4.763 → +3.937` (`-0.826`) | `1.289 → 1.749` (`+0.461`) | tách 9 ô trượt thành bậc 1 (gần đạt) |
| 15 | `biendoi_0134` | Biến đổi | `json_schema` | 12 `[1,1,10]` | 10/12 | `+1.810 → +1.272` (`-0.538`) | `1.061 → 0.803` (`-0.258`) | tách 1 ô trượt thành bậc 1 (gần đạt) |
| 16 | `sangtao_0019` | Sáng tạo | `ifeval` | 12 `[2,0,10]` | 11/12 | `+0.568 → +1.091` (`+0.523`) | `1.171 → 0.890` (`-0.281`) | 1 ô lệch pass vs bậc=2 |
| 17 | `sangtao_0127` | Sáng tạo | `ifeval` | 12 `[2,0,10]` | 11/12 | `+0.568 → +1.091` (`+0.523`) | `1.171 → 0.890` (`-0.281`) | 1 ô lệch pass vs bậc=2 |
| 18 | `sangtao_0815` | Sáng tạo | `llm_judge` | 12 `[1,6,5]` | 5/12 | `+3.676 → +3.202` (`-0.474`) | `1.353 → 1.375` (`+0.022`) | tách 6 ô trượt thành bậc 1 (gần đạt) |
| 19 | `biendoi_0213` | Biến đổi | `json_schema` | 12 `[1,1,10]` | 10/12 | `+2.062 → +2.527` (`+0.465`) | `1.277 → 1.371` (`+0.094`) | tách 1 ô trượt thành bậc 1 (gần đạt) |
| 20 | `biendoi_0295` | Biến đổi | `json_schema` | 12 `[1,1,10]` | 10/12 | `+2.062 → +2.527` (`+0.465`) | `1.277 → 1.371` (`+0.094`) | tách 1 ô trượt thành bậc 1 (gần đạt) |

### 5.4. Top 20 câu có $|\Delta a_i|$ lớn nhất so với 2PL cũ

| # | `item_id` | Nhóm | `grading` | Ô thật `[b0,b1,b2]` | `pass` cũ | $a_{\text{2PL}} \to a_{\text{3bậc}}$ ($\Delta a$) | $b_{\text{2PL}} \to b_{\text{3bậc}}$ ($\Delta b$) | Nguyên nhân |
|---:|---|---|---|---|---:|---:|---:|---|
| 1 | `sangtao_2211` | Sáng tạo | `llm_judge` | 12 `[3,7,2]` | 2/12 | `1.399 → 2.224` (`+0.825`) | `+4.752 → +4.312` (`-0.439`) | tách 7 ô trượt thành bậc 1 (gần đạt) |
| 2 | `hanhdong_0021` | Hành động | `tool_call` | 12 `[7,1,4]` | 4/12 | `1.476 → 0.887` (`-0.589`) | `+4.447 → +4.057` (`-0.390`) | tách 1 ô trượt thành bậc 1 (gần đạt) |
| 3 | `sangtao_0059` | Sáng tạo | `ifeval` | 12 `[4,0,8]` | 12/12 | `1.171 → 0.583` (`-0.588`) | `-0.895 → +1.701` (`+2.596`) | 4 ô lệch pass vs bậc=2 |
| 4 | `sangtao_0148` | Sáng tạo | `ifeval` | 12 `[2,3,7]` | 7/12 | `1.317 → 1.881` (`+0.565`) | `+2.920 → +2.799` (`-0.121`) | tách 3 ô trượt thành bậc 1 (gần đạt) |
| 5 | `sangtao_0675` | Sáng tạo | `llm_judge` | 12 `[2,0,10]` | 10/12 | `1.401 → 0.846` (`-0.555`) | `+1.514 → +1.257` (`-0.257`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 6 | `sangtao_2295` | Sáng tạo | `llm_judge` | 12 `[1,5,6]` | 6/12 | `1.599 → 2.122` (`+0.524`) | `+3.385 → +3.221` (`-0.163`) | tách 5 ô trượt thành bậc 1 (gần đạt) |
| 7 | `doc_0930` | Đọc | `llm_judge` | 12 `[3,0,9]` | 9/12 | `1.206 → 0.683` (`-0.523`) | `+2.725 → +2.357` (`-0.368`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 8 | `new_dolly_0054` | Đọc | `llm_judge` | 12 `[3,0,9]` | 9/12 | `1.206 → 0.683` (`-0.523`) | `+2.725 → +2.357` (`-0.368`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 9 | `new_techqa_0001` | Đọc | `llm_judge` | 12 `[3,0,9]` | 9/12 | `1.206 → 0.683` (`-0.523`) | `+2.725 → +2.357` (`-0.368`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 10 | `kienthuc_0003` | Kiến thức | `llm_judge` | 12 `[5,6,1]` | 0/12 | `1.524 → 1.021` (`-0.503`) | `+5.218 → +4.371` (`-0.847`) | 1 ô lệch pass vs bậc=2; tách 6 ô trượt thành bậc 1 (gần đạt) |
| 11 | `sangtao_0659` | Sáng tạo | `llm_judge` | 12 `[1,7,4]` | 4/12 | `1.554 → 2.027` (`+0.473`) | `+4.048 → +3.598` (`-0.450`) | tách 7 ô trượt thành bậc 1 (gần đạt) |
| 12 | `sangtao_0013` | Sáng tạo | `ifeval` | 12 `[4,0,8]` | 12/12 | `1.171 → 0.709` (`-0.462`) | `-0.895 → +2.007` (`+2.901`) | 4 ô lệch pass vs bậc=2 |
| 13 | `sangtao_0631` | Sáng tạo | `llm_judge` | 12 `[1,9,2]` | 2/12 | `1.289 → 1.749` (`+0.461`) | `+4.763 → +3.937` (`-0.826`) | tách 9 ô trượt thành bậc 1 (gần đạt) |
| 14 | `new_infobench_0056` | Sáng tạo | `llm_judge` | 12 `[3,0,9]` | 9/12 | `1.117 → 0.659` (`-0.458`) | `+1.882 → +1.535` (`-0.347`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 15 | `new_infobench_0055` | Sáng tạo | `llm_judge` | 12 `[2,0,10]` | 10/12 | `1.202 → 0.757` (`-0.446`) | `+1.372 → +1.008` (`-0.364`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 16 | `doc_0907` | Đọc | `llm_judge` | 12 `[3,0,9]` | 9/12 | `1.069 → 0.631` (`-0.438`) | `+2.590 → +2.164` (`-0.426`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 17 | `sangtao_2056` | Sáng tạo | `ifeval` | 12 `[0,3,9]` | 9/12 | `1.147 → 1.582` (`+0.435`) | `+1.907 → +1.747` (`-0.160`) | tách 3 ô trượt thành bậc 1 (gần đạt) |
| 18 | `doc_0837` | Đọc | `llm_judge` | 12 `[2,0,10]` | 10/12 | `1.183 → 0.764` (`-0.420`) | `+2.077 → +1.747` (`-0.330`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 19 | `new_dolly_0069` | Đọc | `llm_judge` | 12 `[2,0,10]` | 10/12 | `1.183 → 0.764` (`-0.420`) | `+2.077 → +1.747` (`-0.330`) | dịch nhẹ thang θ / ngưỡng d[t,1] |
| 20 | `new_dolly_0069_vi` | Đọc | `llm_judge` | 12 `[2,0,10]` | 10/12 | `1.183 → 0.764` (`-0.420`) | `+2.077 → +1.747` (`-0.330`) | dịch nhẹ thang θ / ngưỡng d[t,1] |

