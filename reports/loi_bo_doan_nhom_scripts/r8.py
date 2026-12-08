import os; os.environ["OMP_NUM_THREADS"]="1"
from irt_router.predictor.runtime import PredictorRuntime
rt=PredictorRuntime()
D="\n\nChỉ trả lời đáp án cuối, không giải thích."
M="\n\nChỉ trả lời chữ cái của phương án đúng.\n\n"
cases=[
("T0 gốc","Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ."),
("T1 kiểu gsm8k (đuôi đáp án)","Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ."+D),
("T2 kiểu polymath (LaTeX + đuôi)","Chứng minh rằng tập các số nguyên tố $\mathbb{P}$ là vô hạn, tức là $|\mathbb{P}| = \infty$."+D),
("T3 kiểu trắc nghiệm vigetext","Tập hợp các số nguyên tố có bao nhiêu phần tử?"+M+"A. $10$\nB. $100$\nC. $1000$\nD. Vô hạn"),
("C0 gốc","Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình."),
("C1 kiểu MBPP tiếng Việt","Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình.\n\nHàm phải khớp tên hàm và cách gọi trong các test sau:\n```python\n\nassert topo_sort(3, [(0, 1), (1, 2)]) == [0, 1, 2]\nassert topo_sort(2, [(0, 1), (1, 0)]) is None\n```"),
("C2 kiểu MBPP tiếng Anh","Write a python function to perform topological sort on a directed graph, returning None if the graph has a cycle.\n\nThe function must match the function name and calls in the following existing tests:\n```python\n\nassert topo_sort(3, [(0, 1), (1, 2)]) == [0, 1, 2]\nassert topo_sort(2, [(0, 1), (1, 0)]) is None\n```"),
("C3 kiểu HumanEval","Complete the Python function according to the specification in the following code:\n\n```python\nfrom typing import List, Optional, Tuple\n\n\ndef topo_sort(n: int, edges: List[Tuple[int, int]]) -> Optional[List[int]]:\n    \"\"\" Return a topological order of a directed graph with n nodes, or None if it has a cycle.\n    >>> topo_sort(3, [(0, 1), (1, 2)])\n    [0, 1, 2]\n    \"\"\"\n\n```"),
]
for k,q in cases:
    o=rt.predict({"messages":[{"role":"user","content":q}]})
    p=o["p_group"]
    print(f"{k} || {o['predicted_group']} || SL {p['Suy luận']:.3f} | ST {p['Sáng tạo']:.3f}")
