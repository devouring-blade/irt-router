import os; os.environ["OMP_NUM_THREADS"]="1"
import json,numpy as np,collections,time
from irt_router.predictor.runtime import PredictorRuntime
from irt_router.features.request import extract_all_features_from_parsed, parse_request_parts
from irt_router.features.text import format_request_text
rt=PredictorRuntime()
rows=[json.loads(l) for l in open("data/benchmark/requests.jsonl",encoding="utf-8")]
E=[];NP=[];grp=[];spl=[];src=[]
t0=time.time()
for r in rows:
    p=parse_request_parts(r)
    t=format_request_text(p["full_question"],p["tools"],p["choices"],prefix=rt.prefix)
    E.append(rt.encoder.encode_text(t))
    f=extract_all_features_from_parsed(p,0,0); NP.append(f["n_paragraphs"])
    grp.append(r["provenance"]["irt_operation"]); spl.append(r["split"]); src.append(r["provenance"]["source"])
E=np.array(E); print("encode s",round(time.time()-t0))
np.savez("C:/Users/LENOVO/AppData/Local/Temp/claude/s/362743319519/scratchpad/train_emb.npz",E=E,grp=grp,spl=spl,src=src,NP=NP)
grp=np.array(grp); NP=np.array(NP)
print("\n== n_paragraphs = 1 theo nhóm")
for g in rt.groups: m=grp==g; print(f"  {g}: {100*(NP[m]==1).mean():.0f}% (n={m.sum()})")
q=np.load("C:/Users/LENOVO/AppData/Local/Temp/claude/s/362743319519/scratchpad/q_emb.npy")
def nrm(a): return a/np.linalg.norm(a,axis=1,keepdims=True)
S=nrm(q)@nrm(E).T
texts=[ [m for m in r["request"]["messages"] if m["role"]=="user"][-1]["content"] for r in rows]
for k,name in enumerate(["Toán","Code","Chào"]):
    idx=np.argsort(-S[k])[:10]
    print(f"\n== {name}: 10 câu train gần nhất (cosine e5)  nhóm: {collections.Counter(grp[idx]).most_common()}")
    for i in idx[:6]: print(f"   {S[k,i]:.3f} {grp[i]:9s} {src[i]:14s} {texts[i][:90]!r}")
# kNN chi embedding: train -> test
tr=np.array(spl)=="train"; te=~tr
St=nrm(E[te])@nrm(E[tr]).T
pred=[collections.Counter(grp[tr][np.argsort(-s)[:10]]).most_common(1)[0][0] for s in St]
print("\nkNN-10 chỉ embedding, đúng nhóm trên test:", round(np.mean(np.array(pred)==grp[te]),3))
