# Chấm điểm 0–10 phần `code_tests`

## 1. Tổng quan
- Tổng số ô: **608** (train: 512, test: 96)
- Nguồn câu hỏi: humaneval = 367 ô, mbpp = 241 ô
- Theo `pass` gốc: `pass=True` = 598, `pass=False` = 10
- Theo `score_source`: `tests_ratio` = 583, `fallback_pass` = 25
- Thời gian chạy sandbox: 1684.8s

## 2. Phân bố điểm theo model

| Model | Số ô | TB (0–10) | Min | Max | Điểm = 10 | 0 < Điểm < 10 | Điểm = 0 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `chat-claude-haiku-5-5` | 81 | 9.877 | 0.00 | 10.00 | 80 | 0 | 1 |
| `chat-claude-opus-5-5` | 29 | 10.000 | 10.00 | 10.00 | 29 | 0 | 0 |
| `chat-claude-sonnet-5-5` | 29 | 10.000 | 10.00 | 10.00 | 29 | 0 | 0 |
| `chat-gemini-4-carbon` | 29 | 10.000 | 10.00 | 10.00 | 29 | 0 | 0 |
| `chat-gemini-4-hydrogen` | 29 | 9.655 | 0.00 | 10.00 | 28 | 0 | 1 |
| `chat-gemini-4-neon` | 29 | 10.000 | 10.00 | 10.00 | 29 | 0 | 0 |
| `chat-gpt-6.2-astra` | 29 | 9.655 | 0.00 | 10.00 | 28 | 0 | 1 |
| `chat-gpt-6.2-sol` | 29 | 9.655 | 0.00 | 10.00 | 28 | 0 | 1 |
| `deepseek-v4-flash` | 81 | 10.000 | 10.00 | 10.00 | 81 | 0 | 0 |
| `gemini-3.1-flash-lite` | 81 | 9.821 | 0.00 | 10.00 | 78 | 2 | 1 |
| `gpt-5.6-luna` | 81 | 9.753 | 0.00 | 10.00 | 79 | 0 | 2 |
| `qwen-flash` | 81 | 9.678 | 0.00 | 10.00 | 76 | 3 | 2 |

## 3. Kiểm tra đối chiếu với `pass`
- Ô `pass=True` nhưng `score_0_10 != 10`: **4**
- Ô `pass=False` nhưng `score_0_10 == 10`: **0**

### Danh sách ô lệch (không tự sửa)

| item_id | model | split | source | pass | pass_code | regrade | score_0_10 | passed/total | ghi chú |
|---|---|---|---|---|---|---|---:|---|---|
| `suyluan_0091` | `chat-claude-haiku-5-5` | test | humaneval | `True` | `False` | `recheck_false_fail` | 0.0000 | 0/1 | ok |
| `suyluan_0091` | `chat-gemini-4-hydrogen` | test | humaneval | `True` | `False` | `recheck_false_fail` | 0.0000 | 0/1 | ok |
| `suyluan_0091` | `chat-gpt-6.2-astra` | test | humaneval | `True` | `False` | `recheck_false_fail` | 0.0000 | 0/1 | ok |
| `suyluan_0091` | `chat-gpt-6.2-sol` | test | humaneval | `True` | `False` | `recheck_false_fail` | 0.0000 | 0/1 | ok |

## 4. Chi tiết các ô `pass=False` (10 ô)

| item_id | model | split | source | passed/total | score_0_10 | score_source |
|---|---|---|---|---|---:|---|
| `suyluan_0020` | `qwen-flash` | train | humaneval | 4/5 | 8.0000 | `tests_ratio` |
| `suyluan_0032` | `qwen-flash` | test | humaneval | 12/13 | 9.2308 | `tests_ratio` |
| `suyluan_0048` | `gemini-3.1-flash-lite` | train | humaneval | 4/5 | 8.0000 | `tests_ratio` |
| `suyluan_0055` | `gemini-3.1-flash-lite` | train | humaneval | 3/4 | 7.5000 | `tests_ratio` |
| `suyluan_0070` | `qwen-flash` | train | humaneval | 2/3 | 6.6667 | `tests_ratio` |
| `suyluan_0169` | `gemini-3.1-flash-lite` | train | mbpp | None/3 | 0.0000 | `fallback_pass` |
| `suyluan_0169` | `qwen-flash` | train | mbpp | None/3 | 0.0000 | `fallback_pass` |
| `suyluan_0171` | `gpt-5.6-luna` | train | mbpp | None/3 | 0.0000 | `fallback_pass` |
| `suyluan_0176` | `gpt-5.6-luna` | train | mbpp | None/4 | 0.0000 | `fallback_pass` |
| `suyluan_0176` | `qwen-flash` | train | mbpp | None/4 | 0.0000 | `fallback_pass` |
