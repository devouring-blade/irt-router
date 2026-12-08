# Test 305: bộ đoán v1_retrain vs v2 (chạy 1 lần, 2026-12-08, người dùng duyệt)

Nhãn: provenance.irt_operation. Chỉ đo đoán nhóm (b/a của test không có nhãn GRM). Bản viết lại = cùng 305 câu đã bỏ dấu vân tay (data/router/v2_rewrite).
Không metadata: chỉ đưa `request` (meta.use_case/domain nằm ngoài request). Có metadata: đưa cả bản ghi.

## Có metadata

| | v1 gốc | v2 gốc | v1 viết lại | v2 viết lại |
|---|---:|---:|---:|---:|
| **Đúng nhóm** | 97.7% | 94.4% | 77.7% | 93.4% |
| Log-loss | 0.080 | 0.182 | 0.766 | 0.185 |
| Đọc | 68/68 | 65/68 | 68/68 | 61/68 |
| Biến đổi | 37/37 | 37/37 | 37/37 | 37/37 |
| Kiến thức | 33/38 | 32/38 | 7/38 | 31/38 |
| Suy luận | 50/50 | 49/50 | 18/50 | 50/50 |
| Sáng tạo | 55/57 | 50/57 | 52/57 | 51/57 |
| Hành động | 55/55 | 55/55 | 55/55 | 55/55 |

## Không metadata

| | v1 gốc | v2 gốc | v1 viết lại | v2 viết lại |
|---|---:|---:|---:|---:|
| **Đúng nhóm** | 80.7% | 86.2% | 62.0% | 85.2% |
| Log-loss | 0.634 | 0.496 | 1.728 | 0.528 |
| Đọc | 57/68 | 54/68 | 53/68 | 54/68 |
| Biến đổi | 37/37 | 37/37 | 25/37 | 36/37 |
| Kiến thức | 14/38 | 28/38 | 0/38 | 28/38 |
| Suy luận | 29/50 | 41/50 | 5/50 | 40/50 |
| Sáng tạo | 54/57 | 48/57 | 51/57 | 47/57 |
| Hành động | 55/55 | 55/55 | 55/55 | 55/55 |

