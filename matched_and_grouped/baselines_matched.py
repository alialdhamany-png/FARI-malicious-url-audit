"""Matched-size baselines (same k as FARI per outer fold and classifier), selection stability, runtime.
Same data, outer folds (StratifiedKFold, seed 42), classifiers and hyper-parameter grids as the main reduced run."""
import os, time, json, sys
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from itertools import combinations
from joblib import Parallel, delayed
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import mutual_info_classif, RFE
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
import run_nested_cv as R
from fari import fari_scores
D="/home/sandbox/real_run/"; OUT="/home/sandbox/extra/baselines/"; os.makedirs(OUT,exist_ok=True)
df=pd.read_csv(D+"urls_40k.csv"); y,_=pd.factorize(df["label"])
Xdf=df.drop(columns=["label"]).select_dtypes("number"); feat=list(Xdf.columns); X=Xdf.values.astype(float)
fr=pd.read_csv(D+"results_40k/fold_results.csv"); au=pd.read_csv(D+"results_40k/fari_audit_per_fold.csv")
MAXA=20000; SEED=42
def sel_mi(Xt,yt,k,s):
    mi=mutual_info_classif(Xt[:MAXA],yt[:MAXA],random_state=s); return np.argsort(-mi)[:k], mi
def sel_rf(Xt,yt,k,s):
    rf=RandomForestClassifier(30,n_jobs=2,random_state=s).fit(Xt[:MAXA],yt[:MAXA]); return np.argsort(-rf.feature_importances_)[:k]
def sel_mrmr(Xt,yt,k,s,mi):
    Z=Xt[:MAXA]; sd=Z.std(0); C=np.abs(np.nan_to_num(np.corrcoef(Z.T)))
    C[sd==0,:]=0; C[:,sd==0]=0
    chosen=[int(np.argmax(mi))]; rest=set(range(Z.shape[1]))-set(chosen)
    while len(chosen)<k and rest:
        best=max(rest,key=lambda j: mi[j]-C[j,chosen].mean()); chosen.append(best); rest.discard(best)
    return np.array(chosen)
def sel_corr(Xt,thr=0.95):
    Z=Xt[:MAXA]; C=np.abs(np.nan_to_num(np.corrcoef(Z.T))); keep=[]
    for j in range(Z.shape[1]):
        if all(C[j,i]<thr for i in keep): keep.append(j)
    return np.array(keep)
def fold(k,tr,te):
    Xtr,ytr,Xte,yte=X[tr],y[tr],X[te],y[te]; rows=[]; sets={}; tm={}
    a=au[au.fold==k].set_index("feature").loc[feat]["FARI"].values
    t=time.time(); fari_scores(Xtr,ytr,SEED+k,MAXA,"rank"); tm["FARI"]=time.time()-t
    t=time.time(); _,mi=sel_mi(Xtr,ytr,1,SEED+k); tm["MI-topk"]=time.time()-t
    t=time.time(); sel_rf(Xtr,ytr,1,SEED+k); tm["RF-importance-topk"]=time.time()-t
    t=time.time(); sel_mrmr(Xtr,ytr,1,SEED+k,mi); tm["mRMR"]=time.time()-t+tm["MI-topk"]
    t=time.time(); RFE(RandomForestClassifier(30,n_jobs=2,random_state=SEED+k),n_features_to_select=32,step=0.2).fit(Xtr[:MAXA],ytr[:MAXA]); tm["RFE"]=time.time()-t
    cf=sel_corr(Xtr); sets["Corr-filter(|r|<0.95)"]=cf
    base=R.models(SEED+k,True); rng=np.random.default_rng(SEED+k)
    for name,(est,grid) in base.items():
        kk=int(fr[(fr.fold==k)&(fr.model==name)&(fr.condition=="FARI")].n_features.iloc[0])
        S={"FARI":np.argsort(-a,kind="stable")[:kk],"MI-topk":np.argsort(-mi)[:kk],
           "RF-importance-topk":sel_rf(Xtr,ytr,kk,SEED+k),"mRMR":sel_mrmr(Xtr,ytr,kk,SEED+k,mi),
           "Random-k":np.sort(rng.choice(X.shape[1],kk,replace=False)),"Corr-filter(|r|<0.95)":cf}
        for cn,cols in S.items():
            if cn=="FARI":
                f1=float(fr[(fr.fold==k)&(fr.model==name)&(fr.condition=="FARI")].macro_f1.iloc[0])  # reuse main-run value
            else:
                m=R.tune_fit(est,grid,Xtr[:,cols],ytr,3,SEED+k); f1=f1_score(yte,m.predict(Xte[:,cols]),average="macro")
            rows.append(dict(fold=k,model=name,method=cn,n_features=len(cols),macro_f1=f1))
            if name=="RF": sets[cn]=cols
    return rows,sets,tm
skf=StratifiedKFold(5,shuffle=True,random_state=SEED); t0=time.time()
res=Parallel(n_jobs=2)(delayed(fold)(k,tr,te) for k,(tr,te) in enumerate(skf.split(X,y)))
rows=[r for a,_,_ in res for r in a]; d=pd.DataFrame(rows); d.to_csv(OUT+"matched_baselines_fold.csv",index=False)
base_full=fr[fr.condition=="Full"][["fold","model","macro_f1"]].rename(columns={"macro_f1":"full"})
d=d.merge(base_full,on=["fold","model"]); d["diff_vs_full"]=d.macro_f1-d.full
s=d.groupby(["model","method"]).agg(macro_f1=("macro_f1","mean"),sd=("macro_f1","std"),diff_vs_full=("diff_vs_full","mean"),k=("n_features","mean")).round(4)
s.to_csv(OUT+"matched_baselines_summary.csv")
# stability: mean pairwise Jaccard of RF-condition sets across folds
st=[]
for m in res[0][1].keys():
    S=[set(r[1][m]) for r in res if m in r[1]]
    if len(S)==5: st.append(dict(method=m,jaccard=np.mean([len(a&b)/len(a|b) for a,b in combinations(S,2)])))
pd.DataFrame(st).round(3).to_csv(OUT+"stability_jaccard.csv",index=False)
tmm=pd.DataFrame([r[2] for r in res]).mean().round(2).rename("seconds_selection_step"); tmm.to_csv(OUT+"selection_runtime.csv")
print(s.to_string()); print(pd.DataFrame(st).round(3)); print(tmm); print("done",time.time()-t0)
