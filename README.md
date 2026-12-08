# irt-router — chọn model LLM cho từng request bằng lý thuyết đáp ứng câu hỏi (IRT)

Dịch vụ nhận một request chat (OpenAI-format), ước lượng **độ khó** của request và **năng lực** của từng model, rồi trả về **model rẻ nhất đủ tin cậy**. Không gọi model nào khi định tuyến: toàn bộ chạy trên CPU trong ~50–450 ms, ~1 GB RAM, không cần khóa API.

> **Bản v2 (2026-12-09):** bộ đoán mới, train trên câu gốc và bản viết lại đã bỏ dấu vân tay benchmark, nhãn lấy từ IRT theo điểm (GRM 3 bậc). Đoán đúng nhóm trên 480 request tự nhiên: 53,1 % → 69,0 %; trên test bản viết lại: 77,7 % → 93,4 %. Chi tiết và giới hạn: [docs/v2.md](docs/v2.md). **Các bảng kết quả bên dưới là của bộ đoán v1_retrain**, chưa đo lại với v2.

## Kết quả: router so với dùng một model

Tập test 305 câu, **không dùng khi train**. Cả 12 model đều trả lời thật từng câu và được chấm; không có ô nào điền giả định. Tiền là chi phí API thật của các câu đã chọn; % tiền so với chỉ dùng Carbon (model mốc, đắt thứ nhì). Thứ tự giá rẻ → đắt: Haiku, Qwen, Flash-Lite, Luna, DeepSeek, Hydrogen, Sol, Sonnet, Neon, Opus, Carbon, Astra.

### Cùng độ chính xác, router tốn bao nhiêu

Mỗi dòng: một model dùng một mình, và mức τ **rẻ nhất** của router có % đúng không thấp hơn model đó quá 1 điểm.

| Model đơn | Đúng | Tiền (USD) | Router τ | Router đúng | Router tiền (USD) | Tiền so với model đơn | Độ đúng so với model đơn | Nhận xét |
|---|---|---|---|---|---|---|---|---|
| Haiku | 89,8 % | 0,0308 | 0,50 | 90,2 % | 0,0321 | **tốn hơn 4,4 %** | +0,3 điểm | Cùng mức 1,7 % tiền so với Carbon, router đúng hơn 1 câu. |
| Qwen | 75,4 % | 0,0446 | 0,50 | 90,2 % | 0,0321 | **rẻ hơn 27,9 %** | +14,8 điểm | Qwen vừa đắt hơn Haiku vừa đúng ít hơn; router không bao giờ cần tới. |
| Flash-Lite | 84,6 % | 0,1421 | 0,50 | 90,2 % | 0,0321 | **rẻ hơn 77,4 %** | +5,6 điểm | Như Qwen: bị Haiku và router bỏ xa ở cả hai trục. |
| Luna | 92,5 % | 0,1399 | 0,70 | 91,5 % | 0,0764 | **rẻ hơn 45,4 %** | −1,0 điểm | Luna tốn 7,6 % tiền; router tốn 4,2 % đạt gần tương đương (thua 3 câu). |
| DeepSeek | 94,1 % | 0,6131 | 0,80 | 93,4 % | 0,1666 | **rẻ hơn 72,8 %** | −0,7 điểm | DeepSeek tốn 33,4 %; router τ = 0,85 đạt đúng bằng 94,1 % với 15,0 %. |
| Hydrogen | 97,4 % | 0,5305 | 0,95 | 98,0 % | 0,5430 | **tốn hơn 2,4 %** | +0,7 điểm | Model đơn tốt nhất về giá/chất lượng; router gần cùng giá, hơn 2 câu. Đây là mức router thắng ít nhất. |
| Sol | 97,0 % | 0,6378 | 0,95 | 98,0 % | 0,5430 | **rẻ hơn 14,9 %** | +1,0 điểm | Router vừa rẻ hơn vừa đúng hơn. |
| Sonnet | 95,4 % | 0,7330 | 0,90 | 95,1 % | 0,3161 | **rẻ hơn 56,9 %** | −0,3 điểm | Sonnet tốn 39,9 %; router đạt 95,1 % với 17,2 %. |
| Neon | 98,4 % | 1,5140 | 0,95 | 98,0 % | 0,5430 | **rẻ hơn 64,1 %** | −0,3 điểm | Để đạt 98,0 %, model đơn rẻ nhất là Neon (82,4 %); router cần 29,6 %. Router τ = 0,98 đạt đúng 98,4 % với 47,2 %. |
| Opus | 98,4 % | 1,5851 | 0,95 | 98,0 % | 0,5430 | **rẻ hơn 65,7 %** | −0,3 điểm | Như Neon: chênh 1 câu trên 305, bằng nửa tiền. |
| Carbon | 98,0 % | 1,8365 | 0,95 | 98,0 % | 0,5430 | **rẻ hơn 70,4 %** | 0,0 điểm | Model mốc. Cùng số câu đúng, tiền giảm hơn 3 lần. |
| Astra | 97,7 % | 2,1405 | 0,95 | 98,0 % | 0,5430 | **rẻ hơn 74,6 %** | +0,3 điểm | Đắt nhất (116,6 %) nhưng đúng ít hơn Carbon: đắt hơn không có nghĩa tốt hơn. |

Cột "Độ đúng so với model đơn" là % đúng của router trừ % đúng của model đơn, tính bằng điểm phần trăm; 1 câu trên 305 bằng 0,33 điểm.

### Toàn bộ dải τ

| Cách chạy | Đúng | % đúng | Tiền (USD) | % tiền so với Carbon | Model được dùng nhiều nhất |
|---|---|---|---|---|---|
| Chỉ Haiku (rẻ nhất) | 274 | 89,8 % | 0,0308 | 1,7 % | |
| Chỉ Hydrogen | 297 | 97,4 % | 0,5305 | 28,9 % | |
| Chỉ Neon | 300 | 98,4 % | 1,5140 | 82,4 % | |
| Chỉ Carbon (mốc) | 299 | 98,0 % | 1,8365 | 100,0 % | |
| Chỉ Astra (đắt nhất) | 298 | 97,7 % | 2,1405 | 116,6 % | |
| Router τ = 0,50 | 275 | 90,2 % | 0,0321 | 1,7 % | Haiku 98,7 % |
| Router τ = 0,70 | 279 | 91,5 % | 0,0764 | 4,2 % | Haiku 84 %, Flash-Lite 12 % |
| Router τ = 0,80 | 285 | 93,4 % | 0,1666 | 9,1 % | Haiku 62 %, Luna 20 %, Flash-Lite 12 % |
| Router τ = 0,85 | 287 | 94,1 % | 0,2752 | 15,0 % | Haiku 53 %, Luna 23 %, DeepSeek 15 % |
| Router τ = 0,90 | 290 | 95,1 % | 0,3161 | 17,2 % | Haiku 51 %, DeepSeek 17 %, Luna 16 % |
| **Router τ = 0,95** | **299** | **98,0 %** | **0,5430** | **29,6 %** | Hydrogen 37 %, DeepSeek 21 %, Sol 20 %, Haiku 18 % |
| Router τ = 0,98 | 300 | 98,4 % | 0,8663 | 47,2 % | Hydrogen 38 %, Neon 27 %, Sol 25 % |
| Router τ = 0,99 | 300 | 98,4 % | 1,1047 | 60,2 % | Neon 51 %, Sol 25 %, Carbon 14 % |
| Oracle (biết trước model rẻ nhất làm đúng) | 304 | 99,7 % | 0,0657 | 3,6 % | trần lý thuyết |

Bảng đủ 12 model đơn và phân bố model theo từng τ: [`reports/bao_cao_test_12.md`](reports/bao_cao_test_12.md); bản có cột độ trễ ước tính: [`reports/bang_test_305.md`](reports/bang_test_305.md).

### Đọc kết quả

- **Để đạt 98,0 % đúng**, model đơn rẻ nhất là Neon tốn 82,4 % tiền; router τ = 0,95 tốn 29,6 %. Cùng độ chính xác, tiền giảm gần **3 lần**.
- **Không model đơn nào đúng nhiều hơn router**: trần của cả hai là 98,4 % (Neon, Opus so với router τ ≥ 0,98). Router đạt trần đó với 47,2 % tiền; Neon cần 82,4 %.
- **Ở mọi mức giá, router không thua model đơn cùng giá**: 1,7 % tiền → Haiku 89,8 %, router 90,2 %; ~29 % tiền → Hydrogen 97,4 %, router 98,0 %. Đây là chỗ router thắng ít nhất (2 câu).
- **Đắt hơn không có nghĩa tốt hơn**, đúng với giả thuyết của phương pháp: Astra đắt nhất (116,6 %) nhưng đúng 97,7 %, thấp hơn Carbon; Hydrogen đúng 97,4 % với 28,9 % tiền. Router tự nhận ra điều này qua θ theo nhóm hành vi, không cần người xếp hạng model tay.
- **Oracle** 99,7 % với 3,6 % tiền cho thấy khoảng còn cải thiện nằm ở bộ đoán (log-loss 0,21 trên ô test), không ở quy tắc chọn.

![Pareto tiền – đúng](docs/figures/pareto_tien_dung.png)

Mỗi điểm là một cách chạy; đường Pareto nối các cách không bị cách nào khác vừa rẻ hơn vừa đúng hơn. Trong 12 model đơn chỉ Haiku (rẻ nhất) và Hydrogen nằm trên đường này; 10 model còn lại đều bị một mức router nào đó vừa rẻ hơn vừa đúng hơn.

## Ý tưởng

Cách thông thường là phân loại request theo chủ đề hoặc độ khó rồi gán cứng một model cho mỗi lớp. Cách đó phải gán lại bảng mỗi khi thêm model, và coi "khó" là thuộc tính của riêng câu hỏi. Thực tế độ khó là **quan hệ giữa câu hỏi và model**: cùng một câu, Haiku có thể trượt mà Sol thì đúng. Lý thuyết đáp ứng câu hỏi (IRT, Item Response Theory), vốn dùng để chấm thi chuẩn hóa, mô hình hóa đúng quan hệ đó.

### Mô hình

```
P(model m trả lời đúng câu i) = σ( a_i · ( θ[m, g_i] − b_i ) )          σ(x) = 1 / (1 + e^−x)
θ[m, g] = θ_chung[m] + δ[m, g]
```

| Ký hiệu | Thuộc về | Ý nghĩa |
|---|---|---|
| `b_i` độ khó | câu hỏi | Mức năng lực mà tại đó model có 50 % cơ hội đúng. `b` lớn thì câu khó. |
| `a_i` độ phân biệt | câu hỏi | Độ dốc của đường cong. `a` lớn: model dưới `b` hầu như trượt, trên `b` hầu như đạt. `a` nhỏ: đúng/sai gần như ngẫu nhiên với mọi model. |
| `g_i` nhóm hành vi | câu hỏi | Một trong 6 nhóm bên dưới. |
| `θ_chung[m]` | model | Năng lực chung của model, cùng thang với `b`. Trong sổ: Qwen 1,15 … Carbon 4,81. |
| `δ[m, g]` | model × nhóm | Model mạnh hơn hay yếu hơn mức chung của nó ở nhóm `g`. Ví dụ Haiku: Hành động +1,3, Kiến thức −1,5. |
| `θ[m, g]` | model × nhóm | Số được lưu trong sổ model; thêm model mới nghĩa là thêm một hàng này. |
| `P` | cặp (model, câu) | Xác suất đúng, dùng để quyết định. |
| `τ` ngưỡng | chế độ | Router chọn model **rẻ nhất có `P ≥ τ`**. |

Ví dụ: câu `b = 2,0`, `a = 1,5`, nhóm Suy luận. Haiku có `θ = 2,79` → `P = σ(1,5 × 0,79) = 0,77`. Carbon có `θ = 5,05` → `P = 0,99`. Ở chế độ τ = 0,80 Haiku không đạt, router đi tiếp theo thứ tự giá đến model đầu tiên có `P ≥ 0,80`.

Tham số câu hỏi `(a, b)` và năng lực `θ` của 12 model được fit cùng lúc (MAP, L-BFGS) trên 3.560 câu train với 35.423 ô "model này làm câu này đúng hay sai" đã chấm thật. `a` riêng từng câu thắng `a = 1` (Rasch) và `a` theo loại câu ở 10/10 fold kiểm chéo.

### Sáu nhóm hành vi

Nhóm không phải chủ đề mà là **kiểu việc model phải làm**. Năng lực tách theo nhóm vì một model giỏi gọi tool không nhất thiết giỏi suy luận.

| Nhóm | Model phải làm gì | Loại con | Ví dụ |
|---|---|---|---|
| **Biến đổi** | Đổi dạng thông tin đã có, không thêm nội dung | văn bản → JSON theo schema, dịch, tóm tắt | "Chuyển thông tin trong tài liệu sau thành JSON theo schema…" |
| **Hành động** | Quyết định gọi tool nào, tham số gì, hay không gọi | một tool, nhiều tool song song, lồng nhau, không gọi | "Hiển thị chi tiết sản phẩm XYZ987." kèm danh sách tool |
| **Kiến thức** | Trả lời từ kiến thức có sẵn, không có tài liệu kèm | tổng quát, xã hội, luật | "Thanh niên là công dân Việt Nam từ đủ bao nhiêu tuổi…" |
| **Suy luận** | Tính toán, chứng minh, viết code, viết SQL | toán, khoa học, tài chính, coding, SQL | "Giả sử p là số nguyên tố nhỏ nhất sao cho…" |
| **Sáng tạo** | Tạo văn bản mới theo yêu cầu và ràng buộc | ràng buộc định dạng (IFEval), văn học, văn bản công việc, marketing, hội thoại | "Viết sơ yếu lý lịch… đúng 3 đoạn, không dùng dấu phẩy" |
| **Đọc** | Tìm và dùng thông tin trong tài liệu kèm theo | RAG, trích xuất, phân loại, đọc báo cáo tài chính, đọc luật | "Tài liệu: … Câu hỏi: …" |

Số liệu cho thấy vì sao cần tách: Haiku có `θ` Hành động 3,96 (ngang Sonnet) nhưng Kiến thức 1,12 (gần thấp nhất); Flash-Lite có Đọc 3,11 nhưng Suy luận 1,05; Sol đứng đầu Sáng tạo nhưng thua Hydrogen ở Hành động. Một `θ` duy nhất cho mỗi model sẽ che mất các chênh lệch này.

### Bộ đoán: request mới thì lấy `(a, b, nhóm)` ở đâu

Request thật chưa có đáp án của model nào, nên `(a, b, g)` phải **đoán từ nội dung** trong vài trăm ms trên CPU:

```
request ─► văn bản nối lại (system + user + tools + schema), cắt 512 token
        ─► multilingual-e5-small → vector 384 chiều
        ─► PCA-64 ‖ 45 đặc trưng số ở v2 (v1_retrain: 52) (độ dài, số tool, code, LaTeX, tỉ lệ tiếng Việt, one-hot domain/use_case…)
        ─► 3 LightGBM: p_group (6 nhóm) · b · log a
        ─► P_raw[m] = Σ_g p_group[g] · σ(a·(θ[m,g] − b))   rồi hiệu chỉnh isotonic → P[m]
```

Nhãn train là `(a, b, g)` từ fit IRT chỉ trên câu train; đánh giá 5-fold theo `group_id`; test 305 câu chạy đúng một lần. Cấu hình chốt được chọn qua 4 vòng thử (22 cấu hình: encoder, cách đưa văn bản dài, đặc trưng thêm, đầu ra và hiệu chỉnh): log-loss 0,2465, ECE 0,0018, đoán đúng nhóm 99,0 %, p50 147 ms. Đối chứng bỏ IRT (dự đoán thẳng 12 đầu sigmoid) có log-loss thấp hơn nhưng khi dùng để chọn model lại kém 8,6 điểm, và không thêm được model mới nếu không train lại.

Chi tiết tham số, kiểm chéo, các vòng thử nghiệm và giới hạn: [`docs/phuong_phap.md`](docs/phuong_phap.md). Dữ liệu, nguồn, cách xây ma trận: [`docs/du_lieu.md`](docs/du_lieu.md).

### Năm chế độ

`sieu_tiet_kiem 0,50 · tiet_kiem 0,80 · can_bang 0,85 · dam_bao 0,95 · dam_bao_cao 0,98`. Chế độ suy từ domain (y tế, pháp lý → dam_bao_cao), use-case (coding, SQL, tool → dam_bao), hoặc client đặt qua header `x-router-mode`; client cũng đặt được τ bất kỳ.

## Quy trình đã thực hiện

| Bước | Việc | Kết quả / nơi xem |
|---|---|---|
| 1 | Xây 3.865 request song ngữ dạng gateway doanh nghiệp từ nguồn công khai và kịch bản ứng dụng; định dạng chuẩn OpenAI | `data/benchmark/requests.jsonl`, `reports/goc/dinh_dang_request.md` |
| 2 | Cho 12 model trả lời; chấm bằng 8 bộ chấm, giám khảo chéo hãng; kiểm mù 480 ô, rà 184 ô bị lật | 35.423 ô; `reports/goc/kiem_bo_cham.md` |
| 3 | Fit IRT 2PL đa chiều; chọn `a` theo câu bằng CV 10-fold; bootstrap SE | `reports/goc/bao_cao_fit_irt.md`, `sai_so_theta.md` |
| 4 | Thử 22 cấu hình bộ đoán qua 4 vòng, 5-fold OOF theo `group_id`; chốt theo log-loss + tốc độ + RAM | `reports/goc/bao_cao_train_bo_doan.md`, `thi_nghiem_bo_doan.csv` |
| 5 | Chạy test 305 câu đúng một lần; bảng router so với model đơn; Pareto | `reports/bao_cao_test_12.md`, `docs/figures/` |
| 6 | Chốt 5 chế độ τ; chính sách triển khai (ràng buộc, HITL, dự phòng) | `configs/policies.yaml` |
| 7 | Đóng gói thành dịch vụ, sổ model, quy trình thêm model với regression gate | repo này |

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
  features/     phân tích request → đặc trưng số (v2 dùng 45, v1_retrain 52)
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
docs/           phương pháp, dữ liệu, kiến trúc, thêm model, bộ chấm, triển khai, cấu hình
reports/        bảng test 305 câu, báo cáo test; reports/goc/: báo cáo gốc (fit IRT, train bộ đoán, kiểm bộ chấm)
training_reference/  script huấn luyện gốc (fit IRT, fold, 22 thử nghiệm, xuất model), giữ nguyên văn để tham chiếu
```

Chi tiết từng module và luồng dữ liệu: [`docs/kien_truc.md`](docs/kien_truc.md).

## Giới hạn hiện tại

- **Độ trễ trong sổ là ước tính** từ số công bố (TTFT + token/giây) nhân với số token dự đoán, không phải đo trên hạ tầng của bạn. Có hai cách lấy số thật: client báo qua `POST /latency` (cửa sổ trượt 50 request/model), hoặc chạy `add-model run-test` cho model đó trên 305 câu test với khóa của bạn (xem `docs/them_model_moi.md`, mục đo độ trễ).
- Bộ đoán được train trên dữ liệu song ngữ Việt–Anh dạng request gateway doanh nghiệp (y tế, ô tô, bất động sản, tool-call, SQL, JSON...). Domain khác xa có thể làm `P` lệch; regression gate và log là chỗ phát hiện.
- Chưa có cơ chế cập nhật θ tự động từ dữ liệu thật (ngoài phạm vi phiên bản này).
- `code_tests` cần Docker; `sql_exec` cần 6 file SQLite trong `data/benchmark/sql_dbs/` (581 MB, không commit; đặt `IRT_ROUTER_SQL_DBS` nếu để chỗ khác).

## Giấy phép dữ liệu

Câu hỏi trong `data/benchmark/requests.jsonl` được tổng hợp và dịch từ các bộ công khai (MBPP, HumanEval, BFCL, BIRD, IFEval, GSM8K, MMLU...) cùng dữ liệu tự soạn dạng request doanh nghiệp. Dùng cho nghiên cứu và đánh giá; kiểm tra giấy phép từng nguồn trước khi dùng thương mại.
