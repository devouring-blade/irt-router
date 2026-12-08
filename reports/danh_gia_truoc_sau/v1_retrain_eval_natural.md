> **Đã thay thế (2026-12-08):** số này đo trên bộ phụ CŨ chưa soát (còn câu không phải request thật). Dùng số trên bộ phụ v2: v1_retrain 53,1% → v2 69,0% (`v1_retrain_bophu_v2.jsonl`, `v2_bophu_v2.jsonl`). Con số 97,7% bên dưới là test 305 **có metadata**; không metadata chỉ 80,7% (`bang_test305_v1_vs_v2.md`).

# Mốc TRƯỚC: v1_retrain trên tập câu tự nhiên 480 câu (2026-12-08)

Tập: E:\Work_Space\router-benchmark\data\router\eval_natural\requests_natural.jsonl (480 câu, 6 nhóm × 80, lấy nguyên văn từ data/raw, không trùng 3.865 câu). Script: do_v1_eval_natural.py; kết quả từng câu: v1_retrain_eval_natural.jsonl.

**Đúng nhóm: 54,4%** (so với 97,7% trên test 305).

| Thật \ Đoán | Đọc | Biến đổi | Kiến thức | Suy luận | Sáng tạo | Hành động | Đúng |
|---|---|---|---|---|---|---|---|
| Đọc | 55 | 0 | 0 | 0 | 19 | 6 | 69% |
| Biến đổi | 11 | 14 | 0 | 1 | 49 | 5 | 18% |
| Kiến thức | 3 | 0 | 14 | 0 | 58 | 5 | 18% |
| Suy luận | 21 | 0 | 0 | 28 | 27 | 4 | 35% |
| Sáng tạo | 3 | 0 | 0 | 1 | 70 | 6 | 88% |
| Hành động | 0 | 0 | 0 | 0 | 0 | 80 | 100% |

| Theo | Đúng nhóm |
|---|---|
| Có câu dặn định dạng / không | 75% (63) / 51% (417) |
| Nguồn đã thấy / chưa thấy | 69% (144) / 48% (336) |
| Metadata đủ / chỉ domain / không có | 71% / 41% / 51% |
| Tiếng Anh / Việt / trộn | 60% / 48% / 32% |
| Khó / vừa / dễ (ước tính theo nguồn) | 68% / 55% / 42% |
| Biến thể bỏ dấu | 50% (28) |
