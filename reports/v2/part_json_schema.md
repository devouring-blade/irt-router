# Điểm 0–10 cho nhóm `json_schema`

## 1. Tổng quan & quy tắc chọn ô
- **Nguồn dữ liệu**: `data/gateway/v1/requests.jsonl` và `data/gateway/v1/matrix.jsonl`.
- **Quy tắc chọn ô** (y hệt `scripts/router/v1/step1_2_irt.py`): lấy các ô thật thuộc 12 model `FIT_MODELS`, mỗi cặp `(item_id, model)` duy nhất 1 ô (`run=1`, `error=null`, `pass` kiểu boolean; không lấy ô điền ảo trong bộ nhớ).
- **Số câu `json_schema`**: **318** câu (`liquid_extract`, `irt_subtype = structured`).
- **Tổng số ô**: **2780** (`train`: 2480, `test`: 300).
- **Theo `pass` gốc**: `pass=True` = 2642 (95.04%), `pass=False` = 138 (4.96%).
- **Theo `score_source`**: `field_ratio` = 2780, `fallback_pass` = 0.
- **Trạng thái parse & schema**: hợp lệ schema = 2720, JSON hỏng = 41, sai schema = 19, rỗng = 0.
- **Điểm trung bình toàn bộ**: **9.698** (SD = 1.480). Thời gian chạy: 14.15s.
- **Đầu ra**: `data/gateway/v1/cell_scores/part_json_schema.jsonl`.

## 2. Phân bố điểm theo model

| Model | Số ô | `pass=True` | Điểm TB | SD | `= 0` | `(0, 5)` | `[5, 8)` | `[8, 10)` | `= 10` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `chat-claude-haiku-5-5` | 318 | 314 | 9.956 | 0.230 | 0 | 0 | 0 | 13 | 305 |
| `chat-claude-opus-5-5` | 170 | 170 | 9.961 | 0.194 | 0 | 0 | 0 | 7 | 163 |
| `chat-claude-sonnet-5-5` | 170 | 170 | 9.950 | 0.240 | 0 | 0 | 0 | 8 | 162 |
| `chat-gemini-4-carbon` | 170 | 168 | 9.956 | 0.219 | 0 | 0 | 0 | 8 | 162 |
| `chat-gemini-4-hydrogen` | 170 | 166 | 9.937 | 0.274 | 0 | 0 | 0 | 10 | 160 |
| `chat-gemini-4-neon` | 170 | 168 | 9.956 | 0.224 | 0 | 0 | 0 | 7 | 163 |
| `chat-gpt-6.2-astra` | 170 | 168 | 9.953 | 0.237 | 0 | 0 | 0 | 7 | 163 |
| `chat-gpt-6.2-sol` | 170 | 168 | 9.949 | 0.244 | 0 | 0 | 0 | 8 | 162 |
| `deepseek-v4-flash` | 318 | 310 | 8.674 | 3.348 | 41 | 0 | 0 | 13 | 264 |
| `gemini-3.1-flash-lite` | 318 | 294 | 9.851 | 0.653 | 1 | 0 | 1 | 37 | 279 |
| `gpt-5.6-luna` | 318 | 307 | 9.927 | 0.282 | 0 | 0 | 0 | 23 | 295 |
| `qwen-flash` | 318 | 239 | 9.132 | 2.341 | 18 | 0 | 8 | 65 | 227 |

## 3. Kiểm tra đối chiếu với `pass` (không tự sửa)
- **Ô `pass=True` nhưng `score_0_10 < 10`**: **139** ô (theo `regrade`: `{'recheck_false_fail': 139}`; theo trạng thái: `{'valid_schema': 103, 'invalid_json': 36}`). Toàn bộ 139 ô này là các ô trước đây bộ chấm cứng `graders.py` chấm trượt (`pass_code=False`) nhưng được hậu kiểm LLM (`recheck_false_fail`) đổi `pass=True` (36 ô `deepseek-v4-flash` viết thêm giải thích ngoài khối JSON khiến `graders.obj()` báo lỗi JSON, và 103 ô hợp lệ schema nhưng viết diễn giải/thêm chức danh ở 1–3 trường chưa có trong `json_aliases`).
- **Ô `pass=False` nhưng `score_0_10 == 10`**: **2** ô. Cả 2 ô đều khớp 100% các khóa lá trong `eval.answer`, nhưng model trích dư 1 phần tử trong mảng nên `same_json` của `graders.py` trả `False` do `len(pred_list) != len(gold_list)`.

### 3.1. Danh sách ô `pass=False` nhưng `score_0_10 == 10` (2 ô)

| item_id | model | split | matched/total | score_0_10 | regrade | ghi chú |
|---|---|---|---|---:|---|---|
| `biendoi_0310` | `gpt-5.6-luna` | train | 12/12 | 10.0000 | `None` | other_parties.thừa phần tử mảng (len=2 vs gold=1) |
| `biendoi_0328` | `qwen-flash` | train | 15/15 | 10.0000 | `None` | vaccinations.thừa phần tử mảng (len=4 vs gold=3) |

### 3.2. Danh sách đầy đủ ô `pass=True` nhưng `score_0_10 < 10` (139 ô)

| item_id | model | split | matched/total | score_0_10 | trạng thái | regrade | ghi chú |
|---|---|---|---|---:|---|---|---|
| `biendoi_0004` | `gemini-3.1-flash-lite` | train | 36/37 | 9.7297 | `valid_schema` | `recheck_false_fail` | lệch khóa: ingredients[0].name |
| `biendoi_0007` | `deepseek-v4-flash` | test | 0/15 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0008` | `deepseek-v4-flash` | train | 0/9 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0009` | `deepseek-v4-flash` | train | 0/13 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0019` | `gemini-3.1-flash-lite` | train | 21/22 | 9.5455 | `valid_schema` | `recheck_false_fail` | lệch khóa: items[2].name |
| `biendoi_0022` | `deepseek-v4-flash` | train | 0/12 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0023` | `deepseek-v4-flash` | train | 0/8 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0027` | `deepseek-v4-flash` | train | 0/8 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0038` | `chat-claude-opus-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: host |
| `biendoi_0038` | `chat-claude-sonnet-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: host |
| `biendoi_0038` | `gemini-3.1-flash-lite` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: host |
| `biendoi_0038` | `gpt-5.6-luna` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: host |
| `biendoi_0045` | `deepseek-v4-flash` | train | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0056` | `deepseek-v4-flash` | train | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0058` | `chat-claude-haiku-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: special_requests |
| `biendoi_0058` | `chat-claude-opus-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: special_requests |
| `biendoi_0058` | `deepseek-v4-flash` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: special_requests |
| `biendoi_0058` | `gemini-3.1-flash-lite` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: special_requests |
| `biendoi_0058` | `qwen-flash` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: special_requests |
| `biendoi_0067` | `chat-claude-sonnet-5-5` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0067` | `chat-gemini-4-neon` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0067` | `chat-gpt-6.2-sol` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0067` | `deepseek-v4-flash` | train | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0071` | `gemini-3.1-flash-lite` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: rsvp_contact |
| `biendoi_0071` | `qwen-flash` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: rsvp_contact |
| `biendoi_0074` | `deepseek-v4-flash` | train | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0079` | `chat-claude-haiku-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: rsvp_contact |
| `biendoi_0079` | `gemini-3.1-flash-lite` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: rsvp_contact |
| `biendoi_0079` | `gpt-5.6-luna` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: rsvp_contact |
| `biendoi_0079` | `qwen-flash` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: rsvp_contact |
| `biendoi_0080` | `deepseek-v4-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: issuing_authority |
| `biendoi_0081` | `gemini-3.1-flash-lite` | train | 8/9 | 8.8889 | `valid_schema` | `recheck_false_fail` | lệch khóa: product |
| `biendoi_0086` | `deepseek-v4-flash` | train | 0/17 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0089` | `deepseek-v4-flash` | train | 0/8 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0094` | `deepseek-v4-flash` | train | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0095` | `deepseek-v4-flash` | test | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0096` | `deepseek-v4-flash` | train | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0099` | `deepseek-v4-flash` | train | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0103` | `deepseek-v4-flash` | train | 0/9 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0104` | `chat-gemini-4-carbon` | train | 11/12 | 9.1667 | `valid_schema` | `recheck_false_fail` | lệch khóa: provider_name |
| `biendoi_0104` | `chat-gemini-4-neon` | train | 11/12 | 9.1667 | `valid_schema` | `recheck_false_fail` | lệch khóa: provider_name |
| `biendoi_0104` | `deepseek-v4-flash` | train | 0/12 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0105` | `deepseek-v4-flash` | test | 0/12 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0111` | `deepseek-v4-flash` | train | 0/14 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0111` | `gemini-3.1-flash-lite` | train | 13/14 | 9.2857 | `valid_schema` | `recheck_false_fail` | lệch khóa: organizer |
| `biendoi_0111` | `gpt-5.6-luna` | train | 13/14 | 9.2857 | `valid_schema` | `recheck_false_fail` | lệch khóa: organizer |
| `biendoi_0111` | `qwen-flash` | train | 13/14 | 9.2857 | `valid_schema` | `recheck_false_fail` | lệch khóa: organizer |
| `biendoi_0122` | `chat-gpt-6.2-astra` | test | 8/9 | 8.8889 | `valid_schema` | `recheck_false_fail` | lệch khóa: deposit_amount |
| `biendoi_0122` | `chat-gpt-6.2-sol` | test | 8/9 | 8.8889 | `valid_schema` | `recheck_false_fail` | lệch khóa: deposit_amount |
| `biendoi_0126` | `deepseek-v4-flash` | train | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0127` | `chat-gemini-4-hydrogen` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by |
| `biendoi_0127` | `deepseek-v4-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by |
| `biendoi_0127` | `gemini-3.1-flash-lite` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by |
| `biendoi_0127` | `gpt-5.6-luna` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by |
| `biendoi_0130` | `chat-claude-opus-5-5` | train | 12/14 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: departure_airport, arrival_airport |
| `biendoi_0130` | `chat-claude-sonnet-5-5` | train | 12/14 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: departure_airport, arrival_airport |
| `biendoi_0130` | `chat-gpt-6.2-astra` | train | 12/14 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: departure_airport, arrival_airport |
| `biendoi_0130` | `chat-gpt-6.2-sol` | train | 12/14 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: departure_airport, arrival_airport |
| `biendoi_0138` | `chat-claude-haiku-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0138` | `chat-claude-opus-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0138` | `chat-claude-sonnet-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0138` | `chat-gemini-4-hydrogen` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0138` | `chat-gpt-6.2-astra` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0138` | `chat-gpt-6.2-sol` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0138` | `gpt-5.6-luna` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0141` | `gemini-3.1-flash-lite` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: issuing_authority |
| `biendoi_0151` | `deepseek-v4-flash` | train | 0/14 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0153` | `deepseek-v4-flash` | train | 0/8 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0162` | `deepseek-v4-flash` | train | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0164` | `gemini-3.1-flash-lite` | test | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: issuing_authority |
| `biendoi_0168` | `deepseek-v4-flash` | train | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0172` | `chat-gemini-4-carbon` | train | 22/23 | 9.5652 | `valid_schema` | `recheck_false_fail` | lệch khóa: recipe_name |
| `biendoi_0174` | `deepseek-v4-flash` | train | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0181` | `chat-claude-haiku-5-5` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `chat-gemini-4-carbon` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `chat-gemini-4-hydrogen` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `chat-gemini-4-neon` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `deepseek-v4-flash` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `gemini-3.1-flash-lite` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `gpt-5.6-luna` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0181` | `qwen-flash` | train | 15/16 | 9.3750 | `valid_schema` | `recheck_false_fail` | lệch khóa: car_category |
| `biendoi_0189` | `chat-claude-haiku-5-5` | train | 17/18 | 9.4444 | `valid_schema` | `recheck_false_fail` | lệch khóa: vehicle_make_model |
| `biendoi_0189` | `chat-claude-opus-5-5` | train | 17/18 | 9.4444 | `valid_schema` | `recheck_false_fail` | lệch khóa: vehicle_make_model |
| `biendoi_0189` | `chat-claude-sonnet-5-5` | train | 17/18 | 9.4444 | `valid_schema` | `recheck_false_fail` | lệch khóa: vehicle_make_model |
| `biendoi_0189` | `chat-gemini-4-carbon` | train | 17/18 | 9.4444 | `valid_schema` | `recheck_false_fail` | lệch khóa: vehicle_make_model |
| `biendoi_0195` | `chat-gemini-4-carbon` | train | 7/8 | 8.7500 | `valid_schema` | `recheck_false_fail` | lệch khóa: incident_location |
| `biendoi_0195` | `chat-gemini-4-neon` | train | 7/8 | 8.7500 | `valid_schema` | `recheck_false_fail` | lệch khóa: incident_location |
| `biendoi_0201` | `deepseek-v4-flash` | train | 0/12 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0209` | `deepseek-v4-flash` | train | 0/31 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0213` | `gpt-5.6-luna` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: prescriber_name |
| `biendoi_0214` | `deepseek-v4-flash` | train | 20/21 | 9.5238 | `valid_schema` | `recheck_false_fail` | lệch khóa: payment_terms |
| `biendoi_0215` | `deepseek-v4-flash` | train | 0/9 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0216` | `qwen-flash` | train | 18/21 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: items[0].description, items[1].description, items[2].description |
| `biendoi_0242` | `chat-claude-opus-5-5` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: title |
| `biendoi_0242` | `chat-claude-sonnet-5-5` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: title |
| `biendoi_0242` | `gpt-5.6-luna` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: title |
| `biendoi_0243` | `deepseek-v4-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: current_employer |
| `biendoi_0243` | `gpt-5.6-luna` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: current_employer |
| `biendoi_0243` | `qwen-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: current_employer |
| `biendoi_0246` | `chat-claude-opus-5-5` | train | 14/15 | 9.3333 | `valid_schema` | `recheck_false_fail` | lệch khóa: required_languages[1].level |
| `biendoi_0246` | `deepseek-v4-flash` | train | 14/15 | 9.3333 | `valid_schema` | `recheck_false_fail` | lệch khóa: required_languages[1].level |
| `biendoi_0246` | `gemini-3.1-flash-lite` | train | 14/15 | 9.3333 | `valid_schema` | `recheck_false_fail` | lệch khóa: required_languages[1].level |
| `biendoi_0246` | `gpt-5.6-luna` | train | 14/15 | 9.3333 | `valid_schema` | `recheck_false_fail` | lệch khóa: required_languages[1].level |
| `biendoi_0246` | `qwen-flash` | train | 14/15 | 9.3333 | `valid_schema` | `recheck_false_fail` | lệch khóa: required_languages[1].level |
| `biendoi_0252` | `chat-claude-haiku-5-5` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `chat-claude-sonnet-5-5` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `chat-gemini-4-carbon` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `chat-gemini-4-hydrogen` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `chat-gemini-4-neon` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `chat-gpt-6.2-astra` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `chat-gpt-6.2-sol` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `deepseek-v4-flash` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `gemini-3.1-flash-lite` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `gpt-5.6-luna` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0252` | `qwen-flash` | train | 9/11 | 8.1818 | `valid_schema` | `recheck_false_fail` | lệch khóa: reported_by, assigned_to |
| `biendoi_0254` | `deepseek-v4-flash` | test | 0/10 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0255` | `deepseek-v4-flash` | test | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0256` | `deepseek-v4-flash` | train | 0/12 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0259` | `deepseek-v4-flash` | train | 0/43 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0261` | `deepseek-v4-flash` | train | 8/9 | 8.8889 | `valid_schema` | `recheck_false_fail` | lệch khóa: issuing_authority |
| `biendoi_0266` | `deepseek-v4-flash` | train | 0/11 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0269` | `chat-claude-haiku-5-5` | train | 7/8 | 8.7500 | `valid_schema` | `recheck_false_fail` | lệch khóa: items_returned[0].product_name |
| `biendoi_0273` | `chat-claude-haiku-5-5` | train | 9/10 | 9.0000 | `valid_schema` | `recheck_false_fail` | lệch khóa: train_number |
| `biendoi_0275` | `deepseek-v4-flash` | train | 0/7 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
| `biendoi_0283` | `chat-gemini-4-hydrogen` | test | 11/12 | 9.1667 | `valid_schema` | `recheck_false_fail` | lệch khóa: provider_name |
| `biendoi_0297` | `gpt-5.6-luna` | train | 6/7 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: location |
| `biendoi_0297` | `qwen-flash` | train | 6/7 | 8.5714 | `valid_schema` | `recheck_false_fail` | lệch khóa: location |
| `biendoi_0304` | `qwen-flash` | train | 11/12 | 9.1667 | `valid_schema` | `recheck_false_fail` | lệch khóa: agent_name |
| `biendoi_0309` | `chat-gemini-4-hydrogen` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: course_name |
| `biendoi_0309` | `qwen-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: course_name |
| `biendoi_0311` | `chat-claude-haiku-5-5` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `chat-claude-sonnet-5-5` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `chat-gpt-6.2-astra` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `chat-gpt-6.2-sol` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `deepseek-v4-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `gemini-3.1-flash-lite` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `gpt-5.6-luna` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0311` | `qwen-flash` | train | 10/11 | 9.0909 | `valid_schema` | `recheck_false_fail` | lệch khóa: schedule |
| `biendoi_0323` | `deepseek-v4-flash` | train | 0/12 | 0.0000 | `invalid_json` | `recheck_false_fail` | JSON hỏng theo graders.obj() (vd kèm văn bản giải thích ngoài khối JSON) |
