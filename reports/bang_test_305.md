## Test: router so với dùng một model

Test 305 câu, cả 12 model đều trả lời thật (3660 ô). Bộ đoán train trên 3.560 câu train, chưa thấy câu test. Log-loss của bộ đoán trên các ô test: 0.2112. Tiền = chi phí thật của các ô đã chọn. Trễ = ước tính từ số công bố (Artificial Analysis), không phải đo trực tiếp.

| Cách | Đúng | % đúng | Tiền (USD) | % tiền so với Carbon | Trễ ước tính TB (s) | Model dùng nhiều nhất |
|---|---|---|---|---|---|---|
| Haiku | 274 | 89.8% | 0.0308 | 1.7% | 9.82 |  |
| Qwen | 230 | 75.4% | 0.0446 | 2.4% | 4.88 |  |
| Flash-Lite | 258 | 84.6% | 0.1421 | 7.7% | 10.71 |  |
| Luna | 282 | 92.5% | 0.1399 | 7.6% | 5.49 |  |
| DeepSeek | 287 | 94.1% | 0.6131 | 33.4% | 34.88 |  |
| Hydrogen | 297 | 97.4% | 0.5305 | 28.9% | 11.70 |  |
| Sol | 296 | 97.0% | 0.6378 | 34.7% | 4.93 |  |
| Sonnet | 291 | 95.4% | 0.7330 | 39.9% | 5.43 |  |
| Neon | 300 | 98.4% | 1.5140 | 82.4% | 26.31 |  |
| Opus | 300 | 98.4% | 1.5851 | 86.3% | 16.74 |  |
| Carbon | 299 | 98.0% | 1.8365 | 100.0% | 36.45 |  |
| Astra | 298 | 97.7% | 2.1405 | 116.6% | 6.33 |  |
| **Router τ=0.50** | 275 | 90.2% | 0.0321 | 1.7% | 9.80 | Haiku 99%, Luna 1%, Hydrogen 0% |
| **Router τ=0.60** | 275 | 90.2% | 0.0364 | 2.0% | 9.86 | Haiku 97%, Flash-Lite 2%, Hydrogen 1% |
| **Router τ=0.70** | 279 | 91.5% | 0.0764 | 4.2% | 10.02 | Haiku 84%, Flash-Lite 12%, Luna 2% |
| **Router τ=0.80** | 285 | 93.4% | 0.1666 | 9.1% | 11.13 | Haiku 62%, Luna 20%, Flash-Lite 12% |
| **Router τ=0.85** | 287 | 94.1% | 0.2752 | 15.0% | 13.31 | Haiku 53%, Luna 23%, DeepSeek 15% |
| **Router τ=0.90** | 290 | 95.1% | 0.3161 | 17.2% | 14.71 | Haiku 51%, DeepSeek 17%, Luna 16% |
| **Router τ=0.95** | 299 | 98.0% | 0.5430 | 29.6% | 14.32 | Hydrogen 37%, DeepSeek 21%, Sol 20% |
| **Router τ=0.98** | 300 | 98.4% | 0.8663 | 47.2% | 16.51 | Hydrogen 38%, Neon 27%, Sol 25% |
| **Router τ=0.99** | 300 | 98.4% | 1.1047 | 60.2% | 21.08 | Neon 51%, Sol 25%, Carbon 14% |
| Oracle | 304 | 99.7% | 0.0657 | 3.6% | 10.26 |  |
