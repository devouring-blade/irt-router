import os; os.environ["OMP_NUM_THREADS"]="1"
from irt_router.predictor.runtime import PredictorRuntime
rt=PredictorRuntime()
T="Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ."
C="Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình."
cases=[
("1. Toán gốc",{"messages":[{"role":"user","content":T}]}),
("2. Toán + đuôi",{"messages":[{"role":"user","content":T+"\n\nChỉ trả lời đáp án cuối, không giải thích."}]}),
("3. Toán dài",{"messages":[{"role":"user","content":"Cho dãy số (u_n) xác định bởi u_1 = 2 và u_{n+1} = u_n^2 - u_n + 1 với mọi n ≥ 1. Chứng minh rằng các số hạng của dãy đôi một nguyên tố cùng nhau, từ đó suy ra có vô hạn số nguyên tố. Trình bày lời giải chặt chẽ, đầy đủ từng bước."}]}),
("4. Toán + use_case",{"messages":[{"role":"user","content":T}],"metadata":{"use_case":"calculation"}}),
("5. Code gốc",{"messages":[{"role":"user","content":C}]}),
("6. Code + khung hàm",{"messages":[{"role":"user","content":C+"\n\n```python\ndef topo_sort(n: int, edges: list[tuple[int, int]]) -> list[int] | None:\n    \"\"\"Trả về thứ tự topo, hoặc None nếu có chu trình.\"\"\"\n```"}]}),
("7. Code + use_case",{"messages":[{"role":"user","content":C}],"metadata":{"use_case":"calculation"}}),
("8. Chào gốc",{"messages":[{"role":"user","content":"Xin chào, hôm nay thế nào?"}]}),
]
for k,req in cases:
    o=rt.predict(req)
    print(k,"=>",o["predicted_group"],"|"," | ".join(f"{g} {v:.3f}" for g,v in o["p_group"].items()))
