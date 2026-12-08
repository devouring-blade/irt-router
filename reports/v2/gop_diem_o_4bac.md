# Gộp điểm ô (2026-12-08)

- Tổng ô: 35423; file: `data/gateway/v1/cell_scores.jsonl`

## Ô đã chỉnh

| grading | chỉnh | số ô |
|---|---|---:|
| code_tests | pass_true_to_10 | 4 |
| json_schema | pass_false_to_0 | 2 |
| json_schema | pass_true_to_10 | 139 |
| llm_judge | null_to_0 | 1 |
| tool_call | pass_false_to_0 | 19 |
| tool_call | pass_true_to_10 | 149 |

## Phân bố bậc theo grading

| grading | bậc 0 | bậc 1 | bậc 2 | bậc 3 |
|---|---:|---:|---:|---:|
| code_tests | 5 | 1 | 3 | 599 |
| exact_match | 1080 | 0 | 0 | 4668 |
| ifeval | 154 | 73 | 214 | 1532 |
| json_schema | 26 | 4 | 34 | 2716 |
| llm_judge | 282 | 626 | 1570 | 9617 |
| mcq | 373 | 0 | 0 | 5127 |
| sql_exec | 135 | 0 | 0 | 415 |
| tool_call | 376 | 42 | 20 | 5731 |

## Phân bố bậc theo model

| model | bậc 0 | bậc 1 | bậc 2 | bậc 3 |
|---|---:|---:|---:|---:|
| chat-claude-haiku-5-5 | 297 | 144 | 206 | 3218 |
| chat-claude-opus-5-5 | 79 | 17 | 30 | 2174 |
| chat-claude-sonnet-5-5 | 108 | 63 | 53 | 2077 |
| chat-gemini-4-carbon | 60 | 22 | 243 | 1976 |
| chat-gemini-4-hydrogen | 79 | 41 | 258 | 1923 |
| chat-gemini-4-neon | 65 | 22 | 223 | 1991 |
| chat-gpt-6.2-astra | 92 | 32 | 173 | 2004 |
| chat-gpt-6.2-sol | 87 | 18 | 88 | 2108 |
| deepseek-v4-flash | 202 | 64 | 62 | 3531 |
| gemini-3.1-flash-lite | 462 | 106 | 148 | 3148 |
| gpt-5.6-luna | 232 | 59 | 107 | 3467 |
| qwen-flash | 668 | 158 | 250 | 2788 |
