import os; os.environ["OMP_NUM_THREADS"]="1"
import json,numpy as np
from irt_router.predictor.runtime import PredictorRuntime
from irt_router.features.request import extract_all_features_from_parsed, parse_request_parts, transform_feature_matrix
from irt_router.features.text import format_request_text
rt=PredictorRuntime()
names=[f"emb_pca{i}" for i in range(64)]+list(rt.base_cols)
G=rt.groups; iST=G.index("Sáng tạo"); iSL=G.index("Suy luận")
def X(req):
    parsed=parse_request_parts(req)
    t=format_request_text(parsed["full_question"],parsed["tools"],parsed["choices"],prefix=rt.prefix)
    e=rt.encoder.encode_text(t); f=extract_all_features_from_parsed(parsed,rt.encoder.count_tokens(t),rt.encoder.count_tokens(parsed["full_question"]))
    raw=np.array([[float(f[c]) for c in rt.base_cols]]); fv=transform_feature_matrix(raw,rt.base_cols)
    return np.hstack([rt.bundle["pca"].transform(e[None,:]),fv]).astype(np.float32), f, e
qs={"Toán":"Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ.","Code":"Viết hàm Python sắp xếp topo cho đồ thị có hướng, xử lý chu trình.","Chào":"Xin chào, hôm nay thế nào?"}
booster=rt.bundle["clf_g"].booster_
K=len(G); nf=len(names)
embs={}
for k,q in qs.items():
    x,f,e=X({"messages":[{"role":"user","content":q}]}); embs[k]=e
    c=booster.predict(x,pred_contrib=True)[0].reshape(K,nf+1)
    d=c[iST]-c[iSL]   # >0 day ve Sang tao, <0 day ve Suy luan (log-odds)
    emb_sum=d[:64].sum(); feat_sum=d[64:nf].sum()
    print(f"\n### {k}: chênh log-odds (ST−SL) tổng={d.sum():.2f} | phần embedding={emb_sum:.2f} | phần đặc trưng số={feat_sum:.2f} | gốc={d[-1]:.2f}")
    for i in np.argsort(-np.abs(d[:nf]))[:8]:
        val = f.get(names[i]) if i>=64 else ""
        print(f"   {names[i]:28s} {d[i]:+.2f}  (giá trị={val})")
np.save("C:/Users/LENOVO/AppData/Local/Temp/claude/s/362743319519/scratchpad/q_emb.npy",np.stack(list(embs.values())))
