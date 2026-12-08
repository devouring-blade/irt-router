# Script huấn luyện gốc (tham chiếu)

Các script này tạo ra bộ đoán trong `artifacts/predictor/v1_retrain/`. Chúng được giữ **nguyên văn** từ dự án nghiên cứu để người đọc xem cách fit IRT, chia fold, chạy thử nghiệm và xuất model; chúng **không chạy được trực tiếp** trong repo này vì trỏ tới đường dẫn và ma trận câu trả lời đầy đủ của dự án gốc (`data/gateway/v1/matrix.jsonl`, 35.423 ô). Mã suy luận (features, encoder, hiệu chỉnh, quy tắc chọn) đã được port sang `src/irt_router/` và kiểm parity (ΔP ≤ 3e-8 trên 305 câu test).

| Thứ tự | Script | Việc |
|---|---|---|
| 0 | `env_guard.py` | Đẩy cache về ổ dữ liệu, `OMP_NUM_THREADS=1`, `torch.set_num_threads(1)` |
| 1 | `make_folds_x.py` | Chia 1.987 câu đủ ô thật thành 5 fold cân bằng, giữ `group_id` |
| 2 | `step1_2_irt.py` | Điền ô câu dễ (chỉ trong bộ nhớ), fit IRT 2PL đa chiều, CV `a_mode`, bootstrap SE → `irt_params.json` |
| 3 | `step4_cost_latency.py` | Bảng chi phí quy đổi và độ trễ ước tính theo model |
| 4 | `step3_prepare.py` | Chuẩn bị đặc trưng, nhãn (a, b, nhóm) theo fold |
| 5 | `step3_embed.py` | Embedding theo từng cấu hình (e5-small/base, gte, bge-m3; B1/head-tail/chunk) |
| 6 | `step3_experiments.py` | 22 cấu hình vòng A–D, 5-fold OOF, log-loss với KTC, ECE, `apgr_oof_real`, đo p50/p95/RAM |
| 7 | `retrain_chosen_only.py` | Train lại đúng cấu hình đã chốt (`predictor_chosen.json`) theo OOF |
| 8 | `report_router_vs_single.py` | Bảng router so với model đơn trên train OOF |
| 9 | `step3_export_model.py` | Train trên toàn bộ train, xuất `config.json`, `feature_scaler.json`, `lgbm_bundle.pkl`, `calibrator.json`, ONNX |
| 10 | `final_test_12.py` | Chạy bộ đoán cuối trên 305 câu test đúng một lần, ghi `test_P_12.npz` |
| 11 | `test_analysis_12.py` | Phân tích test: router đạt độ chính xác từng model với giá nào, liệt kê câu sai |
| | `run_all.ps1` | Chạy chuỗi trên khi có dữ liệu trả lời mới |
| | `request_utils.py` | Bộ đặc trưng gốc (đã port sang `src/irt_router/features/request.py`) |
