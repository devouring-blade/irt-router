# irt-router — chọn model LLM cho từng request bằng lý thuyết đáp ứng câu hỏi (IRT)

Dịch vụ nhận một request chat (OpenAI-format), ước lượng **độ khó** của request và **năng lực** của từng model, rồi trả về **model rẻ nhất đủ tin cậy**. Không gọi model nào khi định tuyến: toàn bộ chạy trên CPU trong ~50–450 ms, ~1 GB RAM, không cần khóa API.

| | Kết quả trên 305 câu test (chưa thấy khi train, cả 12 model đều trả lời thật) |
|---|---|
| Model mạnh nhất (Carbon) | 98,0 % đúng, 100 % tiền |
| **Router τ = 0,95** | **98,0 % đúng, 29,6 % tiền** |
| Router τ = 0,98 | 98,4 % đúng, 47,2 % tiền (bằng Opus/Neon, bằng nửa tiền) |
| Router τ = 0,80 | 93,4 % đúng, 9,1 % tiền |
| Model rẻ nhất (Haiku) | 89,8 % đúng, 1,7 % tiền |

Bảng đầy đủ 12 model + 9 ngưỡng τ + oracle: [`reports/bang_test_305.md`](reports/bang_test_305.md). Hình Pareto: [`docs/figures/`](docs/figures/).

![Pareto tiền – đúng](docs/figures/pareto_tien_dung.png)

## Ý tưởng

IRT 2PL (Item Response Theory) là mô hình dùng trong đo lường giáo dục: mỗi **câu hỏi** có độ khó `b` và độ phân biệt `a`, mỗi **thí sinh** có năng lực `θ`, và

```
P(model m trả lời đúng câu i) = σ( a_i · (θ[m, nhóm_i] − b_i) )
```

Ở đây thí sinh là model LLM. Năng lực tách theo **6 nhóm hành vi** (Biến đổi, Hành động, Kiến thức, Suy luận, Sáng tạo, Đọc) vì một model giỏi tool-call không nhất thiết giỏi suy luận: `θ[m, g] = θ_chung[m] + δ[m, g]`.

Tham số câu hỏi `(a, b, nhóm)` được ước lượng từ 3.560 câu train có đáp án thật của 12 model (42.720 ô chấm). Với request **mới**, một **bộ đoán** (encoder e5-small 512 token + 52 đặc trưng + PCA + 3 LightGBM + hiệu chỉnh isotonic) suy ra `(a, b, nhóm)` trong vài trăm ms. Router nhân với `θ` trong sổ model để có `P` cho mọi model, rồi **chọn model rẻ nhất có `P ≥ τ`**; không ai đạt thì chọn `P` cao nhất và gắn cờ cần người duyệt (HITL).

Năm chế độ τ cho năm mức rủi ro: `sieu_tiet_kiem 0,50 · tiet_kiem 0,80 · can_bang 0,85 · dam_bao 0,95 · dam_bao_cao 0,98`. Chế độ có thể suy từ domain (y tế, pháp lý → dam_bao_cao) hay use-case, hoặc do client đặt qua header `x-router-mode`.

## Điểm nổi bật

- **Thêm model mới mà không train lại gì.** Giữ `a, b` cố định, cho model mới làm ~330 câu mốc (đã chọn sẵn, trải đều 6 nhóm × độ khó), chấm, ước lượng `θ` bằng MAP + SD Laplace. Chi phí ước tính được trước khi gọi; mặc định không chạy nếu chưa có `--i-have-approval`. Xem [`docs/them_model_moi.md`](docs/them_model_moi.md).
- **Regression gate** trước khi bật model: SD θ mỗi nhóm ≤ 0,35; ≥ 15 câu/nhóm; mô phỏng trên 305 câu test, % đúng không giảm > 0,5 điểm và tiền không tăng ở cả 5 chế độ.
- **Bộ chấm tái lập**: 7/8 loại (67 % số câu) chấm bằng code (exact_match, mcq, json_schema, ifeval, tool_call, sql_exec, code_tests trong Docker sandbox); chỉ `llm_judge` dùng giám khảo LLM, chấm **chéo hãng** để tránh thiên vị. Xem [`docs/bo_cham.md`](docs/bo_cham.md).
- **Sổ model là nguồn duy nhất** về model (θ, SD, giá, độ trễ, bật/tắt), ghi atomic, có `registry_version` băm nội dung; đổi sổ không cần build lại ảnh Docker.
- **Chính sách triển khai**: lọc theo hãng được phép, trần tiền, trần độ trễ (ước tính + cửa sổ trượt đo thật qua `POST /latency`), chuỗi dự phòng, che PII trong log.

## Cài và chạy

```powershell
python -m venv .venv
.\.venv\Scripts\pip install --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.txt
.\.venv\Scripts\pip install -e ".[dev]"
```

Lần đầu, encoder `intfloat/multilingual-e5-small` (~470 MB) được tải về `HF_HOME` (mặc định `.cache/hf` trong thư mục dự án nếu `HF_HOME` chưa đặt).

```powershell
irt-router models                       # sổ 12 model, rẻ → đắt
irt-router route "Viết hàm Python kiểm tra số nguyên tố" --mode dam_bao
irt-router serve                        # http://127.0.0.1:8090
irt-router report test                  # dựng lại reports/bang_test_305.md
irt-router report pareto                # dựng lại docs/figures/*.png
pytest -q                               # 59 test
```

Gọi dịch vụ:

```powershell
curl -X POST http://127.0.0.1:8090/route -H "content-type: application/json" -H "x-router-mode: dam_bao" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Xin chao\"}]}"
```

Trả về `model`, `api_model`, `vendor`, `P` của mọi model, `fallback_chain`, `est_cost_usd`, `est_latency_s`, `hitl_required`, `reason`. Điểm cuối khác: `GET /health`, `/models`, `/modes`; `POST /latency` (báo độ trễ thật); `POST /admin/reload`, `/admin/registry` (Bearer `IRT_ROUTER_ADMIN_TOKEN`).

Docker: `docker compose up -d --build` (ảnh tự chứa encoder, chạy không cần mạng). Chia sẻ cho người khác hoặc đưa lên AWS: [`docs/trien_khai.md`](docs/trien_khai.md).

## Cấu trúc

```
src/irt_router/
  features/     phân tích request → 52 đặc trưng số
  embedding/    encoder e5-small, chế độ B1 (nối, cắt 512 token), torch hoặc ONNX
  predictor/    nạp gói bộ đoán, suy ra (a, b, nhóm) và P cho mọi model
  core/         toán IRT: fit toàn bộ, fit model mới (Laplace), hiệu chỉnh, quy tắc chọn
  registry/     sổ model: kiểm tra schema, ghi atomic, băm version
  policy/       5 chế độ τ, lọc cứng, ràng buộc trễ/tiền, chuỗi dự phòng, che PII
  graders/      8 bộ chấm + khung giám khảo chéo hãng
  providers/    gọi điểm cuối tương thích OpenAI của 5 hãng (hoặc 1 gateway), đo TTFT
  pipelines/    thêm model: plan → run → grade → fit → gate → register → enable
  evaluation/   bảng router so với model đơn, Pareto, regression gate
  service/      FastAPI
artifacts/      bộ đoán đã train, sổ model, bảng giá/độ trễ
data/anchors/   3.560 câu mốc + token đếm sẵn (để chọn câu và ước tính chi phí khi thêm model)
data/benchmark/ 3.865 request gốc (train + test), P của 12 model trên test, tham số câu test
configs/        policies.yaml · service.yaml · judges.yaml · providers.yaml
docs/           kiến trúc, thêm model, bộ chấm, triển khai
```

Chi tiết từng module và luồng dữ liệu: [`docs/kien_truc.md`](docs/kien_truc.md).

## Giới hạn hiện tại

- **Độ trễ trong sổ là ước tính** từ số công bố (TTFT + token/giây) nhân với số token dự đoán, không phải đo trên hạ tầng của bạn. Có hai cách lấy số thật: client báo qua `POST /latency` (cửa sổ trượt 50 request/model), hoặc chạy `add-model run-test` cho model đó trên 305 câu test với khóa của bạn (xem `docs/them_model_moi.md`, mục đo độ trễ).
- Bộ đoán được train trên dữ liệu song ngữ Việt–Anh dạng request gateway doanh nghiệp (y tế, ô tô, bất động sản, tool-call, SQL, JSON...). Domain khác xa có thể làm `P` lệch; regression gate và log là chỗ phát hiện.
- Chưa có cơ chế cập nhật θ tự động từ dữ liệu thật (ngoài phạm vi phiên bản này).
- `code_tests` cần Docker; `sql_exec` cần 6 file SQLite trong `data/benchmark/sql_dbs/` (581 MB, không commit; đặt `IRT_ROUTER_SQL_DBS` nếu để chỗ khác).

## Giấy phép dữ liệu

Câu hỏi trong `data/benchmark/requests.jsonl` được tổng hợp và dịch từ các bộ công khai (MBPP, HumanEval, BFCL, BIRD, IFEval, GSM8K, MMLU...) cùng dữ liệu tự soạn dạng request doanh nghiệp. Dùng cho nghiên cứu và đánh giá; kiểm tra giấy phép từng nguồn trước khi dùng thương mại.
