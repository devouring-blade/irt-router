# irt-router — chọn model LLM cho từng request bằng lý thuyết đáp ứng câu hỏi (IRT)

Dịch vụ nhận một request chat (OpenAI-format), đoán **độ khó** của request, so với **năng lực** của từng model, rồi chọn model cân giữa xác suất làm đúng và giá. Không gọi model nào khi định tuyến: chạy trên CPU, ~50–450 ms, ~1 GB RAM, không cần khóa API.

Bản hiện tại: **v3** (3.0.0). Bộ đoán train trên bộ câu viết lại đã sửa, P hiệu chỉnh bằng isotonic, quy tắc chọn mặc định là **λ**.

## Dữ liệu

Một bộ duy nhất, `data/benchmark/requests.jsonl`: 3.865 câu đã viết lại để bỏ dấu vân tay benchmark (bản đã sửa lỗi mất thông tin).

| Phần | Số câu | Dùng cho |
|---|---|---|
| train | 3.561 | fit IRT, train bộ đoán, chọn λ |
| test | 304 | chỉ để đo; câu nào cũng có ít nhất một model làm đúng |
| `data/bo_phu/requests_natural.jsonl` | 480 | chỉ để đo khả năng phân nhóm |

Chi tiết: [`docs/du_lieu.md`](docs/du_lieu.md).

## Kết quả trên 304 câu test

% tiền so với dùng Carbon cho mọi câu.

| Chế độ | % đúng | % tiền |
|---|---|---|
| sieu_tiet_kiem | 92,4 | 1,6 |
| tiet_kiem | 95,1 | 3,2 |
| can_bang (mặc định) | 96,4 | 8,7 |
| dam_bao | 96,7 | 17,8 |
| dam_bao_cao | 98,4 | 46,7 |

| Model dùng một mình | % đúng | % tiền |
|---|---|---|
| claude-haiku-5-5 | 90,1 | 1,7 |
| qwen-flash | 75,7 | 2,4 |
| gpt-5.6-luna | 92,8 | 5,1 |
| gemini-3.1-flash-lite | 84,9 | 7,7 |
| deepseek-v4-flash | 94,4 | 8,4 |
| gemini-4-hydrogen | 97,7 | 28,9 |
| gpt-6.2-sol | 97,4 | 34,7 |
| claude-sonnet-5-5 | 95,7 | 39,9 |
| gemini-4-neon | 98,7 | 82,4 |
| claude-opus-5-5 | 98,7 | 86,3 |
| gemini-4-carbon | 98,4 | 100,0 |
| gpt-6.2-astra | 98,0 | 116,5 |

Request chuẩn OpenAI, không metadata, đo qua chính dịch vụ. Tiền = token vào × giá vào + token ra × giá ra theo giá hãng. Mức thấp nhất rẻ hơn Haiku mà đúng hơn; mức cao nhất đúng bằng Carbon với 46,7 % tiền. Bảng đầy đủ: [`reports/v3/bang_ket_qua.html`](reports/v3/bang_ket_qua.html). Chi tiết: [`reports/v3/ket_qua_v3.md`](reports/v3/ket_qua_v3.md).

## Cách chọn model

- P(model m làm đúng) = isotonic(Σ_nhóm p(nhóm) · σ(a · (θ[m, nhóm] − b))). Bộ đoán (e5-small + PCA-64 + 24 đặc trưng + LightGBM) cho `p(nhóm)`, `a`, `b`; `θ` của 12 model trong `artifacts/registry/models.json`.
- Quy tắc **λ** (mặc định): chọn model có `P − λ × giá ước tính / giá tham chiếu` lớn nhất. `dam_bao_cao` chỉ xét model có P ≥ 0,975. λ từng chế độ chọn trên OOF (`scripts/v3/chia_muc.py`).
- Quy tắc **ngưỡng** (gửi `tau` hoặc `selection_rule: threshold`): model rẻ nhất có P ≥ τ.

Phương pháp: [`docs/phuong_phap.md`](docs/phuong_phap.md).

## Cài và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.\.venv\Scripts\pip install -e ".[dev]"
```

```powershell
irt-router models                       # sổ 12 model, rẻ → đắt
irt-router route "Viết hàm Python kiểm tra số nguyên tố" --mode dam_bao
irt-router serve                        # http://127.0.0.1:8090
irt-router report test                  # bảng router (ngưỡng τ) so với model đơn trên 304 câu test
pytest -q
```

API: `POST /route` (chuẩn OpenAI: `model`, `messages`, `tools`, `tool_choice`, `response_format`; thêm `mode`, `tau`, `selection_rule`, `candidates`) trả `model`, `P` của mọi model, `fallback_chain`, `est_cost_usd`. Khác: `GET /health`, `/models`, `/modes`; `POST /latency`; `POST /admin/reload`, `/admin/registry` (Bearer `IRT_ROUTER_ADMIN_TOKEN`).

Docker: `docker compose up -d --build`. Triển khai: [`docs/trien_khai.md`](docs/trien_khai.md). Thêm model mới: [`docs/them_model_moi.md`](docs/them_model_moi.md).

## Cấu trúc

```
src/irt_router/   mã dịch vụ (features, embedding, predictor, core, registry, policy, graders, providers, pipelines, evaluation, service)
artifacts/        predictor/v3 (bộ đoán), registry/models.json (sổ model), cost_latency (giá, độ trễ)
configs/          policies.yaml (chế độ, τ, λ) · service.yaml · judges.yaml · providers.yaml
data/benchmark/   requests.jsonl (bộ dữ liệu), câu trả lời và điểm của 12 model, ma trận đúng/sai/tiền
data/bo_phu/      480 câu tự nhiên đo phân nhóm
data/anchors/     câu mốc để thêm model
data/v3/          embedding, đặc trưng, fold, OOF dùng để train v3
scripts/v3/       chuẩn bị đặc trưng, fit IRT theo fold, train, đánh giá, chọn λ, kiểm đầu cuối
reports/v3/       kết quả v3
docs/             phương pháp, dữ liệu, kiến trúc, thêm model, bộ chấm, triển khai, cấu hình
```

## Giới hạn

- Đoán độ khó `b` còn yếu (tương quan 0,46 với b thật trên OOF), nên router chưa đạt gần mức trần (100 % đúng với 3,6 % tiền nếu chọn đúng model cho từng câu).
- Phân nhóm trên câu tự nhiên còn yếu ở Biến đổi và Kiến thức (62,9 % tổng).
- Độ trễ trong sổ là ước tính từ số công bố.
- `code_tests` cần Docker; `sql_exec` cần 6 file SQLite trong `data/benchmark/sql_dbs/` (không commit).

## Giấy phép dữ liệu

Câu hỏi được tổng hợp và dịch từ các bộ công khai (MBPP, HumanEval, BFCL, BIRD, IFEval, GSM8K, MMLU...) cùng dữ liệu tự soạn dạng request doanh nghiệp, rồi viết lại. Dùng cho nghiên cứu và đánh giá; kiểm tra giấy phép từng nguồn trước khi dùng thương mại.
