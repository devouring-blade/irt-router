import os; os.environ["OMP_NUM_THREADS"]="1"
import json,numpy as np,collections
from irt_router.predictor.runtime import PredictorRuntime
from irt_router.features.request import extract_all_features_from_parsed, parse_request_parts, transform_feature_matrix
from irt_router.features.text import format_request_text
rt=PredictorRuntime()
names=[f"pca{i}" for i in range(64)]+list(rt.base_cols)
for nm,m in [("clf_g",rt.bundle["clf_g"]),("reg_b",rt.bundle["reg_b"]),("reg_a",rt.bundle["reg_a"])]:
    sp=m.booster_.feature_importance("split")
    print(nm,"số lần tách c4_uc_khong_ro:",sp[names.index("c4_uc_khong_ro")],"| c4_dom_chung:",sp[names.index("c4_dom_chung")] if "c4_dom_chung" in names else "-")
cal=rt.calibrator; print("calibrator keys:",list(cal.keys())[:5])
for k,v in cal.items():
    if isinstance(v,list): print("  ",k,"len",len(v),"unique",len(set(np.round(v,4))))
d=np.load("C:/Users/LENOVO/AppData/Local/Temp/claude/s/362743319519/scratchpad/train_emb.npz",allow_pickle=True)
rows=[json.loads(l) for l in open("data/benchmark/requests.jsonl",encoding="utf-8")]
cols=rt.base_cols; tok=rt.encoder
pred=[]
for r,e in zip(rows,d["E"]):
    p=parse_request_parts(r); t=format_request_text(p["full_question"],p["tools"],p["choices"],prefix=rt.prefix)
    f=extract_all_features_from_parsed(p,tok.count_tokens(t),tok.count_tokens(p["full_question"]))
    x=np.hstack([rt.bundle["pca"].transform(e[None,:]),transform_feature_matrix(np.array([[float(f[c]) for c in cols]]),cols)]).astype(np.float32)
    pred.append(rt.groups[int(np.argmax(rt.bundle["clf_g"].predict_proba(x)[0]))])
pred=np.array(pred); g=d["grp"]; s=d["spl"]
for sp in ["train","test"]:
    m=s==sp; print(sp,"đúng nhóm:",round((pred[m]==g[m]).mean(),3),"n=",m.sum())
src=d["src"]; m=(s=="test")&np.isin(src,["students_feedback","hle","vi_gsm8k"])
print("test nguồn chưa thấy: đúng nhóm",round((pred[m]==g[m]).mean(),3),"n=",m.sum())
# b khi them khuon
for q in ["Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ.","Chứng minh rằng có vô hạn số nguyên tố, trình bày chặt chẽ.\n\nChỉ trả lời đáp án cuối, không giải thích."]:
    o=rt.predict({"messages":[{"role":"user","content":q}]}); print("b=%.2f a=%.2f nhóm=%s"%(o["b"],o["a"],o["predicted_group"]), "| P:",{k:round(v,3) for k,v in o["P"].items()})
st=rt.state; print("θ registry keys:",list(st.keys())[:8])
for mname,row in zip(rt.order_cheap,rt.theta_mat): print(f"  {mname:24s}",dict(zip(rt.groups,np.round(row,2))))
