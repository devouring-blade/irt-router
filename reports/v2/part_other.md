# Điểm 0–10 cho nhóm `part_other` (`llm_judge`, `ifeval`, `mcq`, `exact_match`, `sql_exec`)

## 1. Quy tắc chọn ô và tổng quan
- **Nguồn dữ liệu**: `data/gateway/v1/requests.jsonl` (3865 câu) và `data/gateway/v1/matrix.jsonl` (35423 ô).
- **Quy tắc chọn ô** (y hệt `scripts/router/v1/step1_2_irt.py`): lấy các ô thật thuộc 12 model `FIT_MODELS`, mỗi cặp `(item_id, model)` duy nhất 1 ô (`run=1` cho 100% ô, `error=null`, `pass` kiểu boolean; 0 ô ngoài `FIT_MODELS` bị loại; không lấy ô điền ảo trong bộ nhớ).
- **Đầu ra**: `data/gateway/v1/cell_scores/part_other.jsonl` (**25866** dòng; `train`: 23262, `test`: 2604; hợp lệ: 25865, `null`: 1).
- **Theo `score_source`**: `judge_score` = 13935, `ifeval_score` = 132, `pass` = 11798, `null` = 1.
- **Thời gian xử lý**: 6.67s (không gọi API, không chấm lại, không sửa file gốc).

## 2. Số ô theo `grading`

| Grading | Số câu | Tổng ô | Ô `train` | Ô `test` | Hợp lệ | `null` | Nguồn điểm (`score_source`) | Tỷ lệ `pass=True` |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `llm_judge` | 1266 | **12095** | 10943 | 1152 | 12094 | 1 | `null`: 1, `judge_score`: 12094 | 92.48% |
| `ifeval` | 221 | **1973** | 1865 | 108 | 1973 | 0 | `ifeval_score`: 132, `judge_score`: 1841 | 90.02% |
| `mcq` | 728 | **5500** | 4876 | 624 | 5500 | 0 | `pass`: 5500 | 93.22% |
| `exact_match` | 589 | **5748** | 5040 | 708 | 5748 | 0 | `pass`: 5748 | 81.21% |
| `sql_exec` | 47 | **550** | 538 | 12 | 550 | 0 | `pass`: 550 | 75.45% |
| **Tổng** | **2851** | **25866** | **23262** | **2604** | **25865** | **1** | — | **89.58%** |

## 3. Phân bố điểm theo `grading`

| Grading | Ô có điểm | Điểm TB | SD | Trung vị | Min | Max | `= 0` | `(0, 5)` | `[5, 7)` | `[7, 10)` | `= 10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_judge` | 12094 | 9.062 | 1.510 | 10.00 | 0.0 | 10.0 | 2 | 279 | 626 | 4565 | 6622 |
| `ifeval` | 1973 | 8.641 | 2.622 | 10.00 | 0.0 | 10.0 | 131 | 23 | 73 | 627 | 1119 |
| `mcq` | 5500 | 9.322 | 2.515 | 10.00 | 0.0 | 10.0 | 373 | 0 | 0 | 0 | 5127 |
| `exact_match` | 5748 | 8.121 | 3.907 | 10.00 | 0.0 | 10.0 | 1080 | 0 | 0 | 0 | 4668 |
| `sql_exec` | 550 | 7.545 | 4.307 | 10.00 | 0.0 | 10.0 | 135 | 0 | 0 | 0 | 415 |

### Phân bố chi tiết từng mức điểm `0..10` cho `llm_judge` và `ifeval`

| Grading (`score_source`) | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 | `null` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `llm_judge` (tất cả) | 2 | 20 | 49 | 129 | 81 | 275 | 351 | 453 | 1117 | 2995 | 6622 | 1 |
| `ifeval` (`judge_score`) | 0 | 2 | 4 | 8 | 9 | 33 | 40 | 46 | 168 | 413 | 1118 | 0 |
| `ifeval` (`ifeval_score`) | 131 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 1 | 0 |
| `ifeval` (gộp) | 131 | 2 | 4 | 8 | 9 | 33 | 40 | 46 | 168 | 413 | 1119 | 0 |

## 4. Phân bố điểm theo `model`

### 4.1. Tổng hợp trên cả 5 `grading`

| Model | Tổng ô | Ô có điểm | `null` | Điểm TB | SD | `= 0` | `(0, 5)` | `[5, 7)` | `[7, 10)` | `= 10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chat-claude-haiku-5-5` | 2851 | 2851 | 0 | 8.566 | 2.915 | 235 | 46 | 142 | 507 | 1921 |
| `chat-claude-opus-5-5` | 1659 | 1659 | 0 | 9.449 | 2.022 | 67 | 0 | 17 | 135 | 1440 |
| `chat-claude-sonnet-5-5` | 1660 | 1660 | 0 | 9.089 | 2.478 | 98 | 1 | 58 | 188 | 1315 |
| `chat-gemini-4-carbon` | 1660 | 1660 | 0 | 9.073 | 1.844 | 49 | 4 | 22 | 640 | 945 |
| `chat-gemini-4-hydrogen` | 1660 | 1660 | 0 | 8.909 | 2.119 | 68 | 4 | 40 | 604 | 944 |
| `chat-gemini-4-neon` | 1660 | 1660 | 0 | 9.065 | 1.921 | 54 | 5 | 22 | 612 | 967 |
| `chat-gpt-6.2-astra` | 1660 | 1660 | 0 | 9.019 | 2.106 | 67 | 7 | 32 | 551 | 1003 |
| `chat-gpt-6.2-sol` | 1660 | 1660 | 0 | 9.239 | 2.022 | 65 | 4 | 16 | 411 | 1164 |
| `deepseek-v4-flash` | 2845 | 2844 | 1 | 9.237 | 2.284 | 144 | 6 | 58 | 356 | 2280 |
| `gemini-3.1-flash-lite` | 2850 | 2850 | 0 | 8.460 | 3.185 | 309 | 38 | 95 | 444 | 1964 |
| `gpt-5.6-luna` | 2851 | 2851 | 0 | 9.097 | 2.518 | 172 | 27 | 54 | 292 | 2306 |
| `qwen-flash` | 2850 | 2850 | 0 | 7.731 | 3.619 | 393 | 160 | 143 | 452 | 1702 |

### 4.2. Điểm trung bình (số ô hợp lệ) theo `model × grading`

| Model | `llm_judge` | `ifeval` | `mcq` | `exact_match` | `sql_exec` |
|---|---:|---:|---:|---:|---:|
| `chat-claude-haiku-5-5` | 8.79 (1266) | 8.37 (221) | 9.20 (728) | 7.52 (589) | 6.60 (47) |
| `chat-claude-opus-5-5` | 9.73 (824) | 9.09 (124) | 9.58 (265) | 8.98 (401) | 8.67 (45) |
| `chat-claude-sonnet-5-5` | 9.41 (824) | 9.23 (124) | 9.47 (266) | 8.13 (401) | 9.11 (45) |
| `chat-gemini-4-carbon` | 8.94 (824) | 8.52 (124) | 9.66 (266) | 9.13 (401) | 9.11 (45) |
| `chat-gemini-4-hydrogen` | 8.86 (824) | 7.99 (124) | 9.62 (266) | 8.85 (401) | 8.67 (45) |
| `chat-gemini-4-neon` | 8.99 (824) | 8.50 (124) | 9.62 (266) | 8.98 (401) | 9.56 (45) |
| `chat-gpt-6.2-astra` | 9.01 (824) | 8.71 (124) | 9.66 (266) | 8.68 (401) | 9.33 (45) |
| `chat-gpt-6.2-sol` | 9.29 (824) | 9.69 (124) | 9.66 (266) | 8.70 (401) | 9.33 (45) |
| `deepseek-v4-flash` | 9.44 (1264) | 9.19 (221) | 9.59 (727) | 8.53 (585) | 7.45 (47) |
| `gemini-3.1-flash-lite` | 9.06 (1265) | 8.33 (221) | 8.80 (728) | 7.18 (589) | 3.62 (47) |
| `gpt-5.6-luna` | 9.35 (1266) | 9.08 (221) | 9.49 (728) | 8.25 (589) | 6.81 (47) |
| `qwen-flash` | 8.16 (1265) | 7.52 (221) | 8.78 (728) | 5.99 (589) | 2.77 (47) |

## 5. Số ô `null` và lý do (1 ô)

| `item_id` | `model` | `run` | `split` | `grading` | `pass` | Lý do chi tiết |
|---|---|---:|---|---|---|---|
| `sangtao_0525` | `deepseek-v4-flash` | 1 | test | `llm_judge` | `False` | thiếu judge_score (judge_score=null); regrade='truncated_no_answer_as_fail'; finish='length'; response rỗng (0 ký tự); completion_tokens=32000, reasoning_tokens=32001; pass=False, score=0.0 (ô suy luận hết hạn mức 32.000 token không sinh câu trả lời nên `merge_v1.py` gắn `pass=False`, không qua giám khảo LLM) |

## 6. Kiểm tra ô lệch với `pass` (chỉ liệt kê, không tự sửa)

### 6.1. Ô `llm_judge` lệch giữa `pass` và ngưỡng `judge_score >= 7`
- Ô `pass=True` nhưng `judge_score < 7`: **1** ô
- Ô `pass=False` nhưng `judge_score >= 7`: **2** ô
- Nguyên nhân chung: cả 3 ô đều có `regrade='carbon_misgraded'` (kết quả hậu kiểm chỉ cập nhật cờ `pass`, giữ nguyên `judge_score` gốc). Đã giữ nguyên `score_0_10 = judge_score`, **không tự sửa**.

| `item_id` | `model` | `run` | `split` | `pass` | `judge_score` (`score_0_10`) | `judge` | `regrade` | Ghi chú giám khảo (`judge_reason`) |
|---|---|---:|---|---|---:|---|---|---|
| `doc_1024` | `chat-claude-sonnet-5-5` | 1 | test | `True` | 5.0 | `gemini-4-neon-high` | `carbon_misgraded` | tra loi dung chinh xac kenh jira va so lieu theo tai lieu, nhung de bai bang tieng anh ma cau tra loi lai viet bang tieng viet |
| `kienthuc_0003` | `chat-claude-sonnet-5-5` | 1 | train | `False` | 7.0 | `gemini-4-neon-high-chat` | `carbon_misgraded` | Trung thực thừa nhận không chắc nguyên văn chính thức để tránh bịa đặt và nêu đúng một số giá trị thực tế của VietinBank như khách hàng làm trung tâm, đổi mới sáng tạo, hiệu quả, bền vững. Tuy nhiên chưa nêu đúng và đủ ba triết lý hoạt động chính thức, còn thiếu ý Phát triển con người là then chốt. |
| `sangtao_0799` | `chat-gpt-6.2-sol` | 1 | train | `False` | 7.0 | `gemini-4-neon-high` | `carbon_misgraded` | Ca 3 bai review deu dat 800-1000 tu, dung bo cuc 4 phan, the hien kien thuc am thuc Nhat theo mua va phan tich gia tri tien bac rat chac chan, nhung viet theo kieu gia dinh se tim kiem gi thay vi trai nghiem thuc te qua nhieu lan den an nhu de yeu cau. |

### 6.2. Ghi nhận bổ sung trên các nhóm còn lại (`ifeval`, `mcq`, `exact_match`, `sql_exec`)
- `mcq`, `exact_match`, `sql_exec`: lấy trực tiếp từ `pass` (`True -> 10`, `False -> 0`) nên **0 ô lệch** với `pass` (tránh được 340 ô có `score=0.0` cũ sau `regrade='recheck_false_fail'`).
- `ifeval` có `judge_score` (1.841 ô): **0 ô lệch** (`pass=True` đều có `judge_score in [7, 10]`; `pass=False` đều có `judge_score in [1, 6]`).
- `ifeval` thiếu `judge_score` dùng `score * 10` (132 ô, `score_source='ifeval_score'`): có **30** ô `pass=True` nhưng `score=0.0` (`score_0_10=0.0`) do `regrade='recheck_false_fail'` lật `pass` sang `True` mà không cập nhật trường `score` (0 ô `pass=False` mà `score_0_10 >= 7`). Theo đúng quy tắc đề bài, giữ nguyên `score_0_10 = 0.0`, **không tự sửa**:

| `item_id` | `model` | `run` | `split` | `pass` | `score` gốc | `score_0_10` | `score_source` | `regrade` |
|---|---|---:|---|---|---:|---:|---|---|
| `sangtao_0013` | `chat-claude-opus-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0013` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0013` | `gemini-3.1-flash-lite` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0013` | `qwen-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0019` | `gpt-5.6-luna` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0023` | `chat-claude-sonnet-5-5` | 1 | test | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0023` | `deepseek-v4-flash` | 1 | test | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0023` | `gemini-3.1-flash-lite` | 1 | test | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0023` | `qwen-flash` | 1 | test | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0059` | `chat-claude-haiku-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0059` | `chat-claude-opus-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0059` | `chat-claude-sonnet-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0059` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0077` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0100` | `gpt-5.6-luna` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `chat-claude-sonnet-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `chat-gemini-4-carbon` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `chat-gemini-4-neon` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `chat-gpt-6.2-sol` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `gemini-3.1-flash-lite` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0115` | `gpt-5.6-luna` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0120` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0127` | `gpt-5.6-luna` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_0158` | `chat-claude-sonnet-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_2086` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_2089` | `chat-claude-haiku-5-5` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_2089` | `gemini-3.1-flash-lite` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_2120` | `gpt-5.6-luna` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
| `sangtao_2123` | `deepseek-v4-flash` | 1 | train | `True` | 0.0 | 0.0 | `ifeval_score` | `recheck_false_fail` |
