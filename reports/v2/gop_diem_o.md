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

| grading | bậc 0 | bậc 1 | bậc 2 |
|---|---:|---:|---:|
| code_tests | 5 | 5 | 598 |
| exact_match | 1080 | 0 | 4668 |
| ifeval | 154 | 73 | 1746 |
| json_schema | 26 | 112 | 2642 |
| llm_judge | 282 | 626 | 11187 |
| mcq | 373 | 0 | 5127 |
| sql_exec | 135 | 0 | 415 |
| tool_call | 376 | 68 | 5725 |

## Phân bố bậc theo model

| model | bậc 0 | bậc 1 | bậc 2 |
|---|---:|---:|---:|
| chat-claude-haiku-5-5 | 297 | 150 | 3418 |
| chat-claude-opus-5-5 | 79 | 17 | 2204 |
| chat-claude-sonnet-5-5 | 108 | 64 | 2129 |
| chat-gemini-4-carbon | 60 | 24 | 2217 |
| chat-gemini-4-hydrogen | 79 | 45 | 2177 |
| chat-gemini-4-neon | 65 | 24 | 2212 |
| chat-gpt-6.2-astra | 92 | 37 | 2172 |
| chat-gpt-6.2-sol | 87 | 21 | 2193 |
| deepseek-v4-flash | 202 | 71 | 3586 |
| gemini-3.1-flash-lite | 462 | 138 | 3264 |
| gpt-5.6-luna | 232 | 72 | 3561 |
| qwen-flash | 668 | 221 | 2975 |
