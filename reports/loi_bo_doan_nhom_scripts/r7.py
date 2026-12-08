import os; os.environ["OMP_NUM_THREADS"]="1"
from irt_router.predictor.runtime import PredictorRuntime
rt=PredictorRuntime()
qs=[
"Xin chào, hôm nay thế nào?",
"Chào bạn, hôm nay bạn thế nào?",
"Hello, hôm nay ổn không?",
"Xin chào!",
"Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ.",
"Chứng minh rằng tập các số nguyên tố là vô hạn.",
"Hãy chứng minh có vô số số nguyên tố.",
"Chứng minh rằng có vô hạn số nguyên tố.",
"Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình.",
"Viết hàm Python sắp xếp topo cho đồ thị có hướng.",
"Viết code Python thực hiện topological sort, báo lỗi nếu đồ thị có chu trình.",
"Cài đặt thuật toán Kahn bằng Python để sắp xếp topo đồ thị có hướng.",
]
for q in qs:
    o=rt.predict({"messages":[{"role":"user","content":q}]})
    p=o["p_group"]
    print(f"{q} || {o['predicted_group']} || ST {p['Sáng tạo']:.3f} | SL {p['Suy luận']:.3f}")
