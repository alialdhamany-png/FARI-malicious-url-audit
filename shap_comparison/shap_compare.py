"""SHAP vs FARI on the same outer folds (reduced 40k run, StratifiedKFold(5, seed 42)).
Per fold: LightGBM (50 trees, num_leaves 31) fit on the outer-training partition; TreeExplainer SHAP on a
fixed random subset of 1000 training rows; ranking = mean |SHAP| summed over classes.
Compared with the FARI scores (audit file of the main run) from the same training partition."""
import os
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ[v]="1"
import sys, time, numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from itertools import combinations
from scipy.stats import kendalltau
import shap
from lightgbm import LGBMClassifier
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
sys.path.insert(0,"/home/sandbox/extra"); import run_nested_cv as R
D="/home/sandbox/real_run/"; OUT="/home/sandbox/extra/shap_cmp/"; SEED=42
df=pd.read_csv(D+"urls_40k.csv"); y,_=pd.factorize(df["label"])
Xdf=df.drop(columns=["label"]).select_dtypes("number"); feat=list(Xdf.columns); X=Xdf.values.astype(float)
au=pd.read_csv(D+"results_40k/fari_audit_per_fold.csv"); fr=pd.read_csv(D+"results_40k/fold_results.csv")
dup=[f for f in feat if f.endswith(".1") and f[:-2] in feat]
skf=StratifiedKFold(5,shuffle=True,random_state=SEED); rows=[]; rk={"FARI":{}, "SHAP":{}}; sets={"FARI":{},"SHAP":{}}
def jac(a,b): a,b=set(a),set(b); return len(a&b)/len(a|b)
for k,(tr,te) in enumerate(skf.split(X,y)):
    t=time.time()
    a=au[au.fold==k].set_index("feature").loc[feat]["FARI"].values
    m=LGBMClassifier(n_estimators=50,n_jobs=2,random_state=SEED+k,verbose=-1).fit(X[tr],y[tr])
    sub=np.random.default_rng(SEED+k).choice(tr,1000,replace=False)
    sv=shap.TreeExplainer(m).shap_values(X[sub])
    sv=np.stack(sv,-1) if isinstance(sv,list) else sv                       # (n, p, classes)
    imp=np.abs(sv).mean(0).sum(-1) if sv.ndim==3 else np.abs(sv).mean(0)
    rk["FARI"][k]=a; rk["SHAP"][k]=imp
    kk=int(fr[(fr.fold==k)&(fr.model=="LGBM")&(fr.condition=="FARI")].n_features.iloc[0])
    S_f=np.argsort(-a,kind="stable")[:kk]; S_s=np.argsort(-imp,kind="stable")[:kk]
    sets["FARI"][k]=S_f; sets["SHAP"][k]=S_s
    base,grid=R.models(SEED+k,True)["LGBM"]
    mm=R.tune_fit(base,grid,X[tr][:,S_s],y[tr],3,SEED+k); f1s=f1_score(y[te],mm.predict(X[te][:,S_s]),average="macro")
    f1f=float(fr[(fr.fold==k)&(fr.model=="LGBM")&(fr.condition=="FARI")].macro_f1.iloc[0])
    tau=kendalltau(a,imp)[0]
    r=dict(fold=k,k=kk,kendall_tau_FARI_SHAP=tau,
           jaccard_top10=jac(np.argsort(-a)[:10],np.argsort(-imp)[:10]),jaccard_top20=jac(np.argsort(-a)[:20],np.argsort(-imp)[:20]),
           jaccard_retained=jac(S_f,S_s),f1_FARI=f1f,f1_SHAPtopk=f1s,secs=time.time()-t)
    di={f:i for i,f in enumerate(feat)}
    pairs=[(imp[di[f[:-2]]],imp[di[f]]) for f in dup]
    r["dup_pairs_mean_share_of_copy"]=float(np.mean([c/(o+c) if o+c>0 else .5 for o,c in pairs]))
    r["dup_pairs_both_in_SHAP_topk"]=int(sum((di[f] in S_s) and (di[f[:-2]] in S_s) for f in dup))
    r["dup_pairs_both_in_FARI_retained"]=int(sum((di[f] in S_f) and (di[f[:-2]] in S_f) for f in dup))
    rows.append(r); print(k,round(time.time()-t),r,flush=True)
d=pd.DataFrame(rows); d.to_csv(OUT+"shap_vs_fari_fold.csv",index=False)
st=[dict(method=m,jaccard_top20=np.mean([jac(np.argsort(-rk[m][i])[:20],np.argsort(-rk[m][j])[:20]) for i,j in combinations(range(5),2)]),
         jaccard_retained=np.mean([jac(sets[m][i],sets[m][j]) for i,j in combinations(range(5),2)]),
         mean_pairwise_kendall=np.mean([kendalltau(rk[m][i],rk[m][j])[0] for i,j in combinations(range(5),2)])) for m in rk]
pd.DataFrame(st).round(3).to_csv(OUT+"ranking_stability.csv",index=False)
mean_imp=pd.DataFrame({"feature":feat,"mean_abs_SHAP":np.mean([rk["SHAP"][k] for k in range(5)],0),"mean_FARI":np.mean([rk["FARI"][k] for k in range(5)],0)})
mean_imp.sort_values("mean_abs_SHAP",ascending=False).to_csv(OUT+"mean_importance.csv",index=False)
print(d.drop(columns="secs").mean().round(4)); print(pd.DataFrame(st).round(3))
