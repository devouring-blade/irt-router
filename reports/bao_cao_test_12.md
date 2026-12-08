# Báo cáo test router 12 model
Tập test: 305 câu (không dùng khi train). Mọi số liệu tính trên ô thật: câu trả lời thật của từng model, đã chấm. Không có ô điền giả định.
Quy ước:
• P: xác suất bộ đoán cho rằng model làm đúng câu đó (P = σ(a(θ − b)), θ là năng lực model, a và b do bộ đoán ước lượng từ nội dung câu).
• τ: ngưỡng. Router xếp 12 model từ rẻ đến đắt, chọn model rẻ nhất có P ≥ τ; nếu không model nào đạt τ thì chọn model có P cao nhất.
• Tiền: tổng chi phí USD thật của 305 câu theo giá API. % tiền tính so với chỉ dùng Carbon.
• Thứ tự giá (rẻ → đắt): Haiku, Qwen, Flash-Lite, Luna, DeepSeek, Hydrogen, Sol, Sonnet, Neon, Opus, Carbon, Astra.
## 1. Bảng kết quả trên tập test
| Cách chạy | Đúng | % đúng | Tiền (USD) | % tiền so với Carbon | Model được dùng (số câu, % câu) |
| Chỉ dùng Haiku | 274 | 89,8% | 0,0308 | 1,7% | Haiku 305 (100%) |
| Chỉ dùng Qwen | 230 | 75,4% | 0,0446 | 2,4% | Qwen 305 (100%) |
| Chỉ dùng Flash-Lite | 258 | 84,6% | 0,1421 | 7,7% | Flash-Lite 305 (100%) |
| Chỉ dùng Luna | 282 | 92,5% | 0,1399 | 7,6% | Luna 305 (100%) |
| Chỉ dùng DeepSeek | 287 | 94,1% | 0,6131 | 33,4% | DeepSeek 305 (100%) |
| Chỉ dùng Hydrogen | 297 | 97,4% | 0,5305 | 28,9% | Hydrogen 305 (100%) |
| Chỉ dùng Sol | 296 | 97,0% | 0,6378 | 34,7% | Sol 305 (100%) |
| Chỉ dùng Sonnet | 291 | 95,4% | 0,7330 | 39,9% | Sonnet 305 (100%) |
| Chỉ dùng Neon | 300 | 98,4% | 1,5140 | 82,4% | Neon 305 (100%) |
| Chỉ dùng Opus | 300 | 98,4% | 1,5851 | 86,3% | Opus 305 (100%) |
| Chỉ dùng Carbon | 299 | 98,0% | 1,8365 | 100,0% | Carbon 305 (100%) |
| Chỉ dùng Astra | 298 | 97,7% | 2,1405 | 116,6% | Astra 305 (100%) |
| Router τ = 0,50 | 275 | 90,2% | 0,0321 | 1,7% | Haiku 301 (98,7%)Luna 2 (0,7%)Hydrogen 1 (0,3%)Flash-Lite 1 (0,3%) |
| Router τ = 0,60 | 275 | 90,2% | 0,0364 | 2,0% | Haiku 296 (97,0%)Flash-Lite 6 (2,0%)Hydrogen 3 (1,0%) |
| Router τ = 0,70 | 279 | 91,5% | 0,0764 | 4,2% | Haiku 257 (84,3%)Flash-Lite 37 (12,1%)Luna 6 (2,0%)Hydrogen 4 (1,3%)DeepSeek 1 (0,3%) |
| Router τ = 0,80 | 285 | 93,4% | 0,1666 | 9,1% | Haiku 190 (62,3%)Luna 61 (20,0%)Flash-Lite 37 (12,1%)DeepSeek 10 (3,3%)Hydrogen 7 (2,3%) |
| Router τ = 0,85 | 287 | 94,1% | 0,2752 | 15,0% | Haiku 163 (53,4%)Luna 70 (23,0%)DeepSeek 45 (14,8%)Hydrogen 17 (5,6%)Neon 5 (1,6%)Flash-Lite 4 (1,3%)Sol 1 (0,3%) |
| Router τ = 0,90 | 290 | 95,1% | 0,3161 | 17,2% | Haiku 155 (50,8%)DeepSeek 52 (17,0%)Luna 48 (15,7%)Hydrogen 34 (11,1%)Flash-Lite 9 (3,0%)Neon 3 (1,0%)Carbon 2 (0,7%)Sol 2 (0,7%) |
| Router τ = 0,95 | 299 | 98,0% | 0,5430 | 29,6% | Hydrogen 113 (37,0%)DeepSeek 63 (20,7%)Sol 60 (19,7%)Haiku 55 (18,0%)Neon 10 (3,3%)Carbon 4 (1,3%) |
| Router τ = 0,98 | 300 | 98,4% | 0,8663 | 47,2% | Hydrogen 116 (38,0%)Neon 83 (27,2%)Sol 75 (24,6%)Carbon 29 (9,5%)Opus 2 (0,7%) |
| Router τ = 0,99 | 300 | 98,4% | 1,1047 | 60,2% | Neon 155 (50,8%)Sol 75 (24,6%)Carbon 42 (13,8%)Opus 18 (5,9%)Hydrogen 15 (4,9%) |
| Oracle (biết trước model rẻ nhất làm đúng) | 304 | 99,7% | 0,0657 | 3,6% | Mức trần lý thuyết, không đạt được trong thực tế |

## 2. Router đạt độ chính xác của từng model với chi phí bao nhiêu
Mỗi dòng: độ chính xác của một model khi dùng một mình, và mức τ rẻ nhất của router có % đúng không thấp hơn model đó quá 1 điểm % (chấp nhận thua tối đa 1%).
| Model | Model đúng | Model tốn (USD) | Router: mức τ | Router đúng (≥ model − 1%) | Router tốn (USD) | Tiền: router so với model | Độ đúng: router so với model |
| Haiku | 274 (89,8%) | 0,0308 | τ = 0,50 | 275 (90,2%) | 0,0321 | Tốn hơn 4,4% | +0,3 điểm % |
| Qwen | 230 (75,4%) | 0,0446 | τ = 0,50 | 275 (90,2%) | 0,0321 | Rẻ hơn 27,9% | +14,8 điểm % |
| Flash-Lite | 258 (84,6%) | 0,1421 | τ = 0,50 | 275 (90,2%) | 0,0321 | Rẻ hơn 77,4% | +5,6 điểm % |
| Luna | 282 (92,5%) | 0,1399 | τ = 0,70 | 279 (91,5%) | 0,0764 | Rẻ hơn 45,4% | -1,0 điểm % |
| DeepSeek | 287 (94,1%) | 0,6131 | τ = 0,80 | 285 (93,4%) | 0,1666 | Rẻ hơn 72,8% | -0,7 điểm % |
| Hydrogen | 297 (97,4%) | 0,5305 | τ = 0,95 | 299 (98,0%) | 0,5430 | Tốn hơn 2,4% | +0,7 điểm % |
| Sol | 296 (97,0%) | 0,6378 | τ = 0,95 | 299 (98,0%) | 0,5430 | Rẻ hơn 14,9% | +1,0 điểm % |
| Sonnet | 291 (95,4%) | 0,7330 | τ = 0,90 | 290 (95,1%) | 0,3161 | Rẻ hơn 56,9% | -0,3 điểm % |
| Neon | 300 (98,4%) | 1,5140 | τ = 0,95 | 299 (98,0%) | 0,5430 | Rẻ hơn 64,1% | -0,3 điểm % |
| Opus | 300 (98,4%) | 1,5851 | τ = 0,95 | 299 (98,0%) | 0,5430 | Rẻ hơn 65,7% | -0,3 điểm % |
| Carbon | 299 (98,0%) | 1,8365 | τ = 0,95 | 299 (98,0%) | 0,5430 | Rẻ hơn 70,4% | +0,0 điểm % |
| Astra | 298 (97,7%) | 2,1405 | τ = 0,95 | 299 (98,0%) | 0,5430 | Rẻ hơn 74,6% | +0,3 điểm % |

## 3. Phân tích
Chi phí tính bằng % so với dùng Carbon cho mọi câu (Carbon = 100%).
• Cùng mức chi phí 1,7%: Haiku đúng 89,8%, router (τ = 0,50) đúng 90,2%.
• Để đạt 92,5%, Luna tốn 7,6%; router chỉ tốn 4,2% (τ = 0,70) đã đạt 91,5%, gần tương đương.
• DeepSeek đạt 94,1% tốn 33,4%; router (τ = 0,85) đạt đúng bằng 94,1%, chỉ tốn 15,0%.
• Sonnet đạt 95,4% tốn 39,9%; router (τ = 0,90) đạt 95,1%, chỉ tốn 17,2%.
• Để đạt ngưỡng 98,0%, model đơn rẻ nhất là Neon, tốn 82,4%; router (τ = 0,95) chỉ tốn 29,6%.
• Mức cao nhất của router là 98,4%: tốn 47,2% với τ = 0,98 và 60,2% với τ = 0,99. Carbon (mốc so sánh) tốn 100% nhưng chỉ đạt 98,0%.
• Không model đơn lẻ nào đúng nhiều hơn router: cao nhất của cả hai đều là 98,4% (model đơn: Neon, Opus).
• Model mạnh hơn, đắt hơn không phải lúc nào cũng tốt hơn (đúng với giả thuyết ban đầu): Neon (82,4%) và Opus (86,3%) rẻ hơn Carbon nhưng đúng nhiều hơn (98,4% so với 98,0%); Astra, model đắt nhất, tốn 116,6% nhưng chỉ đúng 97,7%, thấp hơn Carbon.
Lưu ý:
• Neon, Opus, Astra chỉ chênh Carbon 1 câu trên 305 câu. Ví dụ rõ hơn cho ý trên là Hydrogen: đúng 97,4% với chỉ 28,9% chi phí.
• Ở τ = 0,95, router (98,0%, 29,6%) gần cùng giá với Hydrogen (97,4%, 28,9%); router hơn 2 câu. Đây là mức router thắng ít nhất.