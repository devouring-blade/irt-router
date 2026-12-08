"""Thử 3 câu phát hiện lỗi + vài câu tự đặt trên v1_retrain và v2 (2026-12-09)."""
import os; os.environ["OMP_NUM_THREADS"] = "1"
import json, gc
from pathlib import Path
from irt_router.predictor.runtime import PredictorRuntime
C = [
 ("Xin chào, hôm nay thế nào?", "Sáng tạo"),
 ("Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ.", "Suy luận"),
 ("Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình.", "Suy luận"),
 ("Một cửa hàng giảm giá 20% rồi giảm tiếp 15% trên giá đã giảm. Tổng cộng khách được giảm bao nhiêu phần trăm?", "Suy luận"),
 ("Thủ đô của Úc là thành phố nào?", "Kiến thức"),
 ("Theo luật lao động Việt Nam, người lao động được nghỉ phép năm bao nhiêu ngày?", "Kiến thức"),
 ("translate into english \"Cuộc họp chiều nay dời sang 4 giờ, mọi người nhớ mang laptop.\"", "Biến đổi"),
 ("Chuyển bảng này sang JSON giúp mình:\nten,tuoi,thanh_pho\nAn,25,Hà Nội\nBình,30,Đà Nẵng", "Biến đổi"),
 ("Viết một bài thơ ngắn về mùa thu Hà Nội.", "Sáng tạo"),
 ("Đọc đoạn sau và cho biết công ty có bao nhiêu nhân viên: Công ty ABC thành lập năm 2010, hiện có 250 nhân viên làm việc tại ba văn phòng.", "Đọc"),
]
M = {"v1_retrain": r"E:\Work_Space\irt-router\artifacts\predictor\v1_retrain", "v2": r"E:\Work_Space\irt-router\artifacts\predictor\v2"}
res = {}
for m, d in M.items():
    rt = PredictorRuntime(Path(d))
    res[m] = []
    for q, _ in C:
        ip = rt.item_params({"messages": [{"role": "user", "content": q}]})
        pg = dict(zip(rt.groups, map(float, ip["p_group"])))
        top = max(pg, key=pg.get)
        res[m].append((top, pg[top]))
    del rt; gc.collect()
out = Path(__file__).with_name("thu_cau_tay.md")
lines = ["| # | Câu | Nhóm đúng | v1_retrain | v2 |", "|---|---|---|---|---|"]
for i, (q, g) in enumerate(C):
    f = lambda t: (f"**{t[0]}**" if t[0] != g else t[0]) + f" ({t[1]:.2f})"
    lines.append(f"| {i+1} | {q.replace(chr(10),' / ')[:90]} | {g} | {f(res['v1_retrain'][i])} | {f(res['v2'][i])} |")
out.write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
