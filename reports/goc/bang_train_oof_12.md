## Train (OOF): router so với dùng một model

OOF 5 lượt, 1987 câu X (đủ 12 ô thật), mỗi câu được đánh giá đúng 1 lần bởi bộ đoán chưa thấy nó. Số câu đánh giá từng lượt: {0: 405, 1: 397, 2: 395, 3: 395, 4: 395}. Tiền = chi phí quy đổi thật của các ô.

| Cách | Đúng | % đúng | Tiền (USD) | % tiền so với Carbon | Model dùng nhiều nhất |
|---|---|---|---|---|---|
| Haiku | 1577 | 79.4% | 0.2534 | 1.5% |  |
| Qwen | 1182 | 59.5% | 0.4214 | 2.4% |  |
| Flash-Lite | 1444 | 72.7% | 1.1105 | 6.4% |  |
| Luna | 1715 | 86.3% | 1.4186 | 8.2% |  |
| DeepSeek | 1740 | 87.6% | 4.6934 | 27.0% |  |
| Hydrogen | 1874 | 94.3% | 4.7104 | 27.1% |  |
| Sol | 1893 | 95.3% | 6.2351 | 35.9% |  |
| Sonnet | 1836 | 92.4% | 6.6602 | 38.4% |  |
| Neon | 1908 | 96.0% | 15.0976 | 87.0% |  |
| Opus | 1900 | 95.6% | 16.2173 | 93.4% |  |
| Carbon | 1913 | 96.3% | 17.3564 | 100.0% |  |
| Astra | 1868 | 94.0% | 21.1809 | 122.0% |  |
| **Router τ=0.50** | 1664 | 83.7% | 0.3490 | 2.0% | Haiku 92%, Hydrogen 5%, Flash-Lite 2% |
| **Router τ=0.60** | 1676 | 84.3% | 0.4636 | 2.7% | Haiku 90%, Hydrogen 5%, Flash-Lite 2% |
| **Router τ=0.70** | 1685 | 84.8% | 0.6767 | 3.9% | Haiku 86%, Flash-Lite 4%, Hydrogen 4% |
| **Router τ=0.80** | 1734 | 87.3% | 1.5627 | 9.0% | Haiku 67%, Flash-Lite 12%, Luna 10% |
| **Router τ=0.85** | 1789 | 90.0% | 3.2866 | 18.9% | Haiku 52%, Luna 23%, DeepSeek 8% |
| **Router τ=0.90** | 1807 | 90.9% | 3.8293 | 22.1% | Haiku 48%, Luna 19%, DeepSeek 13% |
| **Router τ=0.95** | 1882 | 94.7% | 5.8734 | 33.8% | Hydrogen 36%, Sol 19%, DeepSeek 18% |
| **Router τ=0.98** | 1911 | 96.2% | 7.8696 | 45.3% | Hydrogen 39%, Sol 26%, Neon 21% |
| **Router τ=0.99** | 1913 | 96.3% | 9.4001 | 54.2% | Neon 41%, Sol 26%, Carbon 16% |
| Oracle | 1970 | 99.1% | 1.4797 | 8.5% |  |
