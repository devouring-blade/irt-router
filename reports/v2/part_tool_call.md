# Điểm 0–10 cho nhóm `tool_call`

- **Nguồn dữ liệu**: `data/gateway/v1/requests.jsonl` và `data/gateway/v1/matrix.jsonl` (quy tắc chọn ô giống `scripts/router/v1/step1_2_irt.py`: 12 model `FIT_MODELS`, `run=1`, không điền ô ảo).
- **Đầu ra**: `data/gateway/v1/cell_scores/part_tool_call.jsonl`.
- **Tổng số ô**: **6169** (`train`: 5509, `test`: 660).
- **Theo `score_source`**: `arg_ratio` = 4550, `fallback_pass` = 1619.

## Phân bố điểm theo model

| Model | Số ô | Điểm TB | = 0 | (0, 5) | [5, 10) | = 10 |
|---|---:|---:|---:|---:|---:|---:|
| `chat-claude-haiku-5-5` | 615 | 9.599 | 12 | 7 | 16 | 580 |
| `chat-claude-opus-5-5` | 442 | 9.711 | 9 | 3 | 3 | 427 |
| `chat-claude-sonnet-5-5` | 442 | 9.695 | 5 | 6 | 11 | 420 |
| `chat-gemini-4-carbon` | 442 | 9.845 | 5 | 2 | 1 | 434 |
| `chat-gemini-4-hydrogen` | 442 | 9.854 | 4 | 3 | 1 | 434 |
| `chat-gemini-4-neon` | 442 | 9.870 | 4 | 2 | 0 | 436 |
| `chat-gpt-6.2-astra` | 442 | 9.338 | 14 | 8 | 27 | 393 |
| `chat-gpt-6.2-sol` | 442 | 9.426 | 15 | 5 | 16 | 406 |
| `deepseek-v4-flash` | 615 | 9.099 | 37 | 9 | 34 | 535 |
| `gemini-3.1-flash-lite` | 615 | 7.869 | 113 | 12 | 27 | 463 |
| `gpt-5.6-luna` | 615 | 9.452 | 22 | 8 | 20 | 565 |
| `qwen-flash` | 615 | 8.489 | 68 | 20 | 25 | 502 |

## Kiểm tra lệch với `pass`

- **Ô `pass=True` nhưng `score_0_10 < 10`**: **149** ô (theo trường `regrade`: {'recheck_false_fail': 109, 'carbon_misgraded': 1, 'qa_tool_recheck': 39}). Giữ nguyên điểm tính theo quy tắc, không tự sửa.
- **Ô `pass=False` nhưng `score_0_10 == 10`**: **19** ô.

### Danh sách ô `pass=True` nhưng `score_0_10 < 10`

| item_id | model | split | source | subtype | score_0_10 | score_source | regrade |
|---|---|---|---|---|---:|---|---|
| `hanhdong_0034` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0036` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0037` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0041` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0049` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0050` | `chat-gpt-6.2-astra` | test | complexfunc | nested | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0061` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 5.2941 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0069` | `chat-gpt-6.2-astra` | test | complexfunc | nested | 3.7500 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0070` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 3.7500 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0070` | `gemini-3.1-flash-lite` | train | complexfunc | nested | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0071` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 3.3333 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0112` | `chat-gpt-6.2-astra` | train | complexfunc | nested | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0128` | `chat-claude-sonnet-5-5` | train | complexfunc | nested | 5.2000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0131` | `chat-claude-haiku-5-5` | train | complexfunc | nested | 6.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0231` | `chat-claude-haiku-5-5` | train | complexfunc | nested | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0231` | `deepseek-v4-flash` | train | complexfunc | nested | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0231` | `gpt-5.6-luna` | train | complexfunc | nested | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0282` | `chat-claude-haiku-5-5` | train | complexfunc | nested | 1.4286 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0282` | `chat-claude-sonnet-5-5` | train | complexfunc | nested | 1.4286 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0282` | `deepseek-v4-flash` | train | complexfunc | nested | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0282` | `gemini-3.1-flash-lite` | train | complexfunc | nested | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0282` | `gpt-5.6-luna` | train | complexfunc | nested | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0282` | `qwen-flash` | train | complexfunc | nested | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0353` | `deepseek-v4-flash` | train | when2call | no_call | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0433` | `gemini-3.1-flash-lite` | train | when2call | no_call | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0534` | `deepseek-v4-flash` | train | xlam_vi | parallel | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0534` | `gpt-5.6-luna` | train | xlam_vi | parallel | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0536` | `chat-claude-sonnet-5-5` | train | xlam_vi | parallel | 3.3333 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0536` | `gemini-3.1-flash-lite` | train | xlam_vi | parallel | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0536` | `qwen-flash` | train | xlam_vi | parallel | 3.3333 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0543` | `chat-claude-sonnet-5-5` | train | xlam_vi | parallel | 9.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0543` | `gpt-5.6-luna` | train | xlam_vi | parallel | 9.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0548` | `deepseek-v4-flash` | train | xlam_vi | parallel | 4.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0559` | `chat-gpt-6.2-astra` | train | xlam_vi | parallel | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0559` | `deepseek-v4-flash` | train | xlam_vi | parallel | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0559` | `qwen-flash` | train | xlam_vi | parallel | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0596` | `qwen-flash` | train | xlam_vi | parallel | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0618` | `chat-gpt-6.2-sol` | train | xlam_vi | parallel | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0630` | `chat-claude-haiku-5-5` | train | xlam_vi | parallel | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0645` | `qwen-flash` | train | xlam_vi | parallel | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0646` | `qwen-flash` | train | xlam_vi | parallel | 8.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0666` | `chat-gpt-6.2-astra` | train | xlam_vi | parallel | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0666` | `deepseek-v4-flash` | train | xlam_vi | parallel | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0666` | `gemini-3.1-flash-lite` | train | xlam_vi | parallel | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0666` | `gpt-5.6-luna` | train | xlam_vi | parallel | 2.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0675` | `chat-claude-sonnet-5-5` | test | benchmax | single_few | 9.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0675` | `chat-gpt-6.2-astra` | test | benchmax | single_few | 9.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0675` | `chat-gpt-6.2-sol` | test | benchmax | single_few | 8.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0675` | `gemini-3.1-flash-lite` | test | benchmax | single_few | 9.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0721` | `deepseek-v4-flash` | test | benchmax | single_few | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0721` | `gpt-5.6-luna` | test | benchmax | single_few | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0739` | `gpt-5.6-luna` | test | benchmax | single_few | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0744` | `chat-gpt-6.2-sol` | test | benchmax | single_few | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0744` | `deepseek-v4-flash` | test | benchmax | single_few | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0744` | `gpt-5.6-luna` | test | benchmax | single_few | 9.2857 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0782` | `gemini-3.1-flash-lite` | train | xlam_vi | single_few | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0784` | `chat-gemini-4-carbon` | train | xlam_vi | single_few | 9.2308 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0784` | `deepseek-v4-flash` | train | xlam_vi | single_few | 9.2308 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0784` | `gpt-5.6-luna` | train | xlam_vi | single_few | 9.2308 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0791` | `gemini-3.1-flash-lite` | train | xlam_vi | single_few | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0798` | `chat-gpt-6.2-astra` | train | xlam_vi | single_few | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0816` | `gemini-3.1-flash-lite` | train | xlam_vi | single_few | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0820` | `chat-claude-haiku-5-5` | train | xlam_vi | single_few | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0820` | `chat-claude-opus-5-5` | train | xlam_vi | single_few | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0820` | `chat-claude-sonnet-5-5` | train | xlam_vi | single_few | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0820` | `deepseek-v4-flash` | train | xlam_vi | single_few | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0820` | `gpt-5.6-luna` | train | xlam_vi | single_few | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0820` | `qwen-flash` | train | xlam_vi | single_few | 7.5000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0822` | `gemini-3.1-flash-lite` | train | xlam_vi | single_few | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0829` | `deepseek-v4-flash` | train | xlam_vi | single_few | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0843` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0847` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0850` | `chat-gpt-6.2-astra` | train | vi_fc_test | single_many | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0850` | `chat-gpt-6.2-sol` | train | vi_fc_test | single_many | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0850` | `gpt-5.6-luna` | train | vi_fc_test | single_many | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0853` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0868` | `chat-gpt-6.2-sol` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0893` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0895` | `chat-gpt-6.2-sol` | train | vi_fc_test | single_many | 0.0000 | `arg_ratio` | `carbon_misgraded` |
| `hanhdong_0901` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0902` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0903` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 0.0000 | `fallback_pass` | `recheck_false_fail` |
| `hanhdong_0907` | `chat-claude-haiku-5-5` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0907` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0907` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0913` | `chat-claude-haiku-5-5` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0918` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0928` | `chat-claude-haiku-5-5` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0929` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0931` | `chat-gpt-6.2-astra` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0931` | `chat-gpt-6.2-sol` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0938` | `chat-claude-haiku-5-5` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0938` | `chat-gpt-6.2-astra` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0948` | `chat-claude-haiku-5-5` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0948` | `chat-gpt-6.2-sol` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0948` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0948` | `gpt-5.6-luna` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0948` | `qwen-flash` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0966` | `gemini-3.1-flash-lite` | test | vi_fc_test | single_many | 6.6667 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `chat-claude-haiku-5-5` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `chat-claude-opus-5-5` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `chat-claude-sonnet-5-5` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `chat-gpt-6.2-astra` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `chat-gpt-6.2-sol` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `deepseek-v4-flash` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `gpt-5.6-luna` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0970` | `qwen-flash` | test | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0987` | `chat-gpt-6.2-astra` | train | vi_fc_test | single_many | 5.0000 | `arg_ratio` | `recheck_false_fail` |
| `hanhdong_0992` | `chat-claude-haiku-5-5` | train | vi_fc_test | single_many | 0.0000 | `arg_ratio` | `recheck_false_fail` |
| `new_bfcl_0001` | `chat-gpt-6.2-astra` | train | bfcl | single_few | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0005_vi` | `gemini-3.1-flash-lite` | train | bfcl | single_few | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0007` | `chat-gpt-6.2-astra` | train | bfcl | single_few | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0015` | `deepseek-v4-flash` | train | bfcl | single_few | 0.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0017_vi` | `deepseek-v4-flash` | train | bfcl | single_few | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0018` | `chat-claude-haiku-5-5` | train | bfcl | single_few | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0022` | `chat-gpt-6.2-astra` | train | bfcl | single_few | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0024_vi` | `chat-gpt-6.2-sol` | train | bfcl | single_few | 0.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0024_vi` | `gemini-3.1-flash-lite` | train | bfcl | single_few | 8.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0026` | `chat-claude-haiku-5-5` | train | bfcl | single_few | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0026` | `chat-claude-opus-5-5` | train | bfcl | single_few | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0030` | `chat-claude-haiku-5-5` | train | bfcl | single_few | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0038` | `gpt-5.6-luna` | train | bfcl | single_many | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0038_vi` | `chat-gpt-6.2-astra` | train | bfcl | single_many | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0048_vi` | `qwen-flash` | train | bfcl | single_many | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0075` | `chat-gpt-6.2-astra` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0075` | `chat-gpt-6.2-sol` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0075_vi` | `chat-gpt-6.2-astra` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0075_vi` | `chat-gpt-6.2-sol` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0075_vi` | `deepseek-v4-flash` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0075_vi` | `qwen-flash` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0078` | `chat-gpt-6.2-sol` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0078` | `deepseek-v4-flash` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0081` | `gemini-3.1-flash-lite` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0081` | `qwen-flash` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0081_vi` | `chat-gpt-6.2-sol` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0081_vi` | `deepseek-v4-flash` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0085` | `chat-gpt-6.2-astra` | train | bfcl | parallel | 8.3333 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0086` | `deepseek-v4-flash` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0088_vi` | `deepseek-v4-flash` | train | bfcl | parallel | 5.0000 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0093` | `deepseek-v4-flash` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0093_vi` | `chat-gpt-6.2-astra` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `recheck_false_fail` |
| `new_bfcl_0093_vi` | `chat-gpt-6.2-sol` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0093_vi` | `deepseek-v4-flash` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0093_vi` | `gpt-5.6-luna` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0102_vi` | `deepseek-v4-flash` | train | bfcl | parallel | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0106` | `deepseek-v4-flash` | train | bfcl | parallel | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0106_vi` | `chat-gpt-6.2-sol` | train | bfcl | parallel | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0106_vi` | `deepseek-v4-flash` | train | bfcl | parallel | 6.6667 | `arg_ratio` | `qa_tool_recheck` |
| `new_bfcl_0110` | `gemini-3.1-flash-lite` | train | bfcl | parallel | 8.7500 | `arg_ratio` | `qa_tool_recheck` |

### Danh sách ô `pass=False` nhưng `score_0_10 == 10`

| item_id | model | split | source | subtype | score_0_10 | score_source | regrade |
|---|---|---|---|---|---:|---|---|
| `hanhdong_0528` | `qwen-flash` | train | xlam_vi | parallel | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0681` | `deepseek-v4-flash` | test | benchmax | single_few | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0687` | `deepseek-v4-flash` | test | benchmax | single_few | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0840` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0868` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0875` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0880` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0920` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0928` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0939` | `chat-gpt-6.2-sol` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0939` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0939` | `gpt-5.6-luna` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0939` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0943` | `deepseek-v4-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0943` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0943` | `gpt-5.6-luna` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0943` | `qwen-flash` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0996` | `gemini-3.1-flash-lite` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
| `hanhdong_0996` | `gpt-5.6-luna` | train | vi_fc_test | single_many | 10.0000 | `arg_ratio` | `None` |
