import os
os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import stats
O="/home/sandbox/real_run/results_40k"; R="/home/sandbox/vifridge/results_ridge_w0.01"
dupg=[('web_ext_ratio','web_ext_ratio.1'),('web_unique_domains','web_unique_domains.1'),('web_favicon','web_favicon.1'),('web_csp','web_csp.1'),('web_xframe','web_xframe.1'),('web_hsts','web_hsts.1'),('web_xcontent','web_xcontent.1'),('web_security_score','web_security_score.1'),('web_forms_count','web_forms_count.1'),('web_password_fields','web_password_fields.1'),('web_hidden_inputs','web_hidden_inputs.1'),('web_has_login','web_has_login.1'),('web_ssl_valid','web_ssl_valid.1')]
def load(d): return pd.read_csv(f"{d}/fold_results.csv"), pd.read_csv(f"{d}/fari_audit_per_fold.csv")
fo,ao=load(O); fr,ar=load(R)
rows=[]; ret=[]
for tag,f,a in [("original (pinv VIF)",fo,ao),("ridge VIF (w=0.01)",fr,ar)]:
    for m in ["RF","XGB","LGBM","LR"]:
        sub=f[(f.model==m)&(f.condition=="FARI")]
        both=drop=one=0; rec_ok=True
        for _,r in sub.iterrows():
            s=a[a.fold==r.fold].set_index("feature").FARI
            sel=set(s.index[s>=r.tau])
            if len(sel)!=r.n_features: rec_ok=False
            for x,y in dupg:
                if x in sel and y in sel: both+=1
                elif x in sel or y in sel: one+=1
                else: drop+=1
        ret.append(dict(variant=tag,model=m,pairs_both_retained=both,pairs_one_retained=one,pairs_both_dropped=drop,pairs_total=both+one+drop,selection_reconstruction_ok=rec_ok))
ret=pd.DataFrame(ret)
# VIF of duplicates
v=[]
for tag,a in [("original (pinv VIF)",ao),("ridge VIF (w=0.01)",ar)]:
    d=a[a.feature.isin([c for g in dupg for c in g])]
    v.append(dict(variant=tag,mean_VIF_duplicate_columns=d.VIF.mean(),median=d.VIF.median(),min=d.VIF.min(),max=d.VIF.max()))
    o=a[~a.feature.isin([c for g in dupg for c in g])]
    v[-1]["mean_VIF_other_columns"]=o.VIF.mean()
v=pd.DataFrame(v)
# F1 per model
m=fo.merge(fr,on=["fold","model","condition"],suffixes=("_orig","_ridge"))
for c in ["Full","RFE"]:
    x=m[m.condition==c]; assert (x.macro_f1_orig-x.macro_f1_ridge).abs().max()==0
f=m[m.condition=="FARI"]; fu=m[m.condition=="Full"]
out=[]
for mod in ["RF","XGB","LGBM","LR"]:
    a=f[f.model==mod].sort_values("fold"); b=fu[fu.model==mod].sort_values("fold")
    d_o=(a.macro_f1_orig.values-b.macro_f1_orig.values); d_r=(a.macro_f1_ridge.values-b.macro_f1_ridge.values)
    try: p_r=stats.wilcoxon(d_r).pvalue
    except Exception: p_r=np.nan
    out.append(dict(model=mod,F1_full=b.macro_f1_orig.mean(),F1_FARI_orig=a.macro_f1_orig.mean(),F1_FARI_ridge=a.macro_f1_ridge.mean(),
      diff_vs_full_orig=d_o.mean(),diff_vs_full_ridge=d_r.mean(),nfeat_orig=a.n_features_orig.mean(),nfeat_ridge=a.n_features_ridge.mean(),
      tau_orig=a.tau_orig.mean(),tau_ridge=a.tau_ridge.mean(),wilcoxon_p_raw_ridge=p_r))
cmp=pd.DataFrame(out)
so=pd.read_csv(f"{O}/stat_tests_holm.csv"); sr=pd.read_csv(f"{R}/stat_tests_holm.csv")
hol=so[(so.A=="FARI")&(so.B=="Full")][["model","mean_diff","p_holm"]].merge(sr[(sr.A=="FARI")&(sr.B=="Full")][["model","mean_diff","mean_diff_ci_low","mean_diff_ci_high","p_holm"]],on="model",suffixes=("_orig","_ridge"))
# FARI score rank corr per fold between variants (Kendall)
kt=[]
for k in range(5):
    x=ao[ao.fold==k].set_index("feature").FARI; y=ar[ar.fold==k].set_index("feature").FARI.reindex(x.index)
    kt.append(stats.kendalltau(x,y)[0])
# selection stability (Jaccard across folds) per variant for RF
def jac(f,a):
    sets=[]
    for k in range(5):
        r=f[(f.model=="RF")&(f.condition=="FARI")&(f.fold==k)].iloc[0]; s=a[a.fold==k].set_index("feature").FARI
        sets.append(set(s.index[s>=r.tau]))
    j=[len(a_&b_)/len(a_|b_) for i,a_ in enumerate(sets) for b_ in sets[i+1:]]; return np.mean(j)
J=(jac(fo,ao),jac(fr,ar))
# per-feature max FARI-score change
cmp.round(4).to_csv("/home/sandbox/vifridge/ridge_vs_original_f1.csv",index=False)
ret.to_csv("/home/sandbox/vifridge/ridge_duplicate_retention.csv",index=False)
v.round(3).to_csv("/home/sandbox/vifridge/ridge_vif_duplicates.csv",index=False)
hol.round(4).to_csv("/home/sandbox/vifridge/ridge_holm_fari_vs_full.csv",index=False)
with open("/home/sandbox/vifridge/ridge_comparison_summary.txt","w") as fh:
    pd.set_option("display.width",250); pd.set_option("display.max_columns",30)
    fh.write("F1 / feature counts\n"+cmp.round(4).to_string(index=False)+"\n\nFARI vs Full Holm\n"+hol.round(4).to_string(index=False)+"\n\nDuplicate retention (13 pairs x 5 folds = 65 per model)\n"+ret.to_string(index=False)+"\n\nVIF duplicates\n"+v.round(3).to_string(index=False)+f"\n\nKendall tau FARI scores orig vs ridge per fold: {np.round(kt,3).tolist()} mean {np.mean(kt):.3f}\nRF selection Jaccard across folds: original {J[0]:.3f} ridge {J[1]:.3f}\nFull/RFE rows identical: True\nFARI mean n_features all models: orig {fo[fo.condition=='FARI'].n_features.mean():.2f} ridge {fr[fr.condition=='FARI'].n_features.mean():.2f}\n")
print(open("/home/sandbox/vifridge/ridge_comparison_summary.txt").read())
# figure
fig,ax=plt.subplots(1,3,figsize=(13,4),dpi=150)
mods=cmp.model; x=np.arange(4); w=.27
ax[0].bar(x-w,cmp.F1_full,w,label="Full",color="#999999"); ax[0].bar(x,cmp.F1_FARI_orig,w,label="FARI original",color="#0072B2"); ax[0].bar(x+w,cmp.F1_FARI_ridge,w,label="FARI ridge VIF",color="#D55E00")
ax[0].set_xticks(x); ax[0].set_xticklabels(mods); ax[0].set_ylim(0.70,0.90); ax[0].set_ylabel("Macro-F1 (5 outer folds)"); ax[0].legend(fontsize=7); ax[0].set_title("Accuracy")
ax[1].bar(x-w/2,cmp.nfeat_orig,w,color="#0072B2",label="original"); ax[1].bar(x+w/2,cmp.nfeat_ridge,w,color="#D55E00",label="ridge VIF")
ax[1].axhline(64,ls=":",color="k"); ax[1].set_xticks(x); ax[1].set_xticklabels(mods); ax[1].set_ylabel("Mean selected features"); ax[1].set_ylim(40,66); ax[1].set_title("Selected features"); ax[1].legend(fontsize=7)
r1=ret[ret.variant.str.startswith("orig")]; r2=ret[ret.variant.str.startswith("ridge")]
ax[2].bar(x-w/2,r1.pairs_both_retained/r1.pairs_total*100,w,color="#0072B2"); ax[2].bar(x+w/2,r2.pairs_both_retained/r2.pairs_total*100,w,color="#D55E00")
ax[2].set_xticks(x); ax[2].set_xticklabels(mods); ax[2].set_ylabel("Duplicate pairs with both copies kept (%)"); ax[2].set_title("Duplicate-column retention")
plt.tight_layout(); plt.savefig("/home/sandbox/outputs/fari_ridge_vif_vs_original.png"); 
