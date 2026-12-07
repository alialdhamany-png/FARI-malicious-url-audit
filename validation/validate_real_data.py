"""Evaluate the manuscript's central claim on the output of run_nested_cv.py (real data).

Claim (RQ4 / hypothesis): FARI-selected feature sets retain macro-F1 relative to Full-65 and RFE while using fewer features.
The non-inferiority margin is NOT fixed by the manuscript, so it must be supplied: --margin 0.01 (example).

  python validate_real_data.py --results results/ --margin 0.01 [--data urls.csv --label type]
Criteria V4/V5 use the point estimate of the mean macro-F1 difference; V6 adds a bootstrap non-inferiority test (see noninf.py):
H0: mean paired outer-fold difference <= -margin, resampling folds with replacement, Holm-adjusted across the model x comparator family.
  python validate_real_data.py --results results/ --margin 0.01 --alpha 0.05 --boot-B 10000 --seed 42
Exit code 0 = every criterion passed, 1 = at least one failed.
A result is evidence only if it comes from the real 651,000-row dataset (criterion V1).
"""
import argparse, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from noninf import bootstrap_noninferiority, holm_adjust

PAPER_COUNTS = {"benign": 428103, "defacement": 96457, "phishing": 93920, "malware": 32520}
ap = argparse.ArgumentParser()
ap.add_argument("--results", required=True); ap.add_argument("--margin", type=float, required=True)
ap.add_argument("--data"); ap.add_argument("--label", default="type")
ap.add_argument("--outer", type=int, default=10)
ap.add_argument("--alpha", type=float, default=0.05, help="one-sided level of the bootstrap non-inferiority test (V6)")
ap.add_argument("--boot-B", type=int, default=10000); ap.add_argument("--seed", type=int, default=42)
a = ap.parse_args()
rows = []
def check(cid, desc, ok, detail=""):
    rows.append((cid, desc, "PASS" if ok else "FAIL", detail)); return ok

# V1 dataset integrity (paper: N = 651,000; 65 features; four classes with the stated counts)
if a.data:
    df = pd.read_csv(a.data); vc = df[a.label].value_counts()
    nfeat = df.drop(columns=[a.label]).select_dtypes("number").shape[1]
    check("V1a", "N = 651,000", len(df) == 651000, f"N={len(df)}")
    check("V1b", "65 numeric features", nfeat == 65, f"p={nfeat}")
    got = {str(k).lower(): int(v) for k, v in vc.items()}
    check("V1c", "class counts match the paper", got == PAPER_COUNTS, str(got))
else:
    rows.append(("V1", "dataset integrity", "SKIP", "no --data given: results are NOT evidence for the paper"))

f = pd.read_csv(os.path.join(a.results, "fold_results.csv"))
t = pd.read_csv(os.path.join(a.results, "stat_tests_holm.csv"))
# V2 protocol completeness
check("V2a", f"{a.outer} outer folds per model x condition", f.groupby(["model", "condition"]).fold.nunique().eq(a.outer).all(),
      str(f.groupby(["model", "condition"]).fold.nunique().unique()))
check("V2b", "4 models x 3 conditions", set(f.model) == {"RF", "XGB", "LGBM", "LR"} and set(f.condition) == {"Full", "RFE", "FARI"},
      f"{sorted(f.model.unique())} / {sorted(f.condition.unique())}")
check("V2c", "tau within the grid {0.1..0.9}", f[f.condition == "FARI"].tau.round(1).isin(np.round(np.arange(.1, 1, .1), 1)).all())
g = f.groupby(["model", "condition"])[["macro_f1", "n_features"]].mean().unstack()
for m in sorted(f.model.unique()):
    nf, nr, nu = g.loc[m, ("n_features", "FARI")], g.loc[m, ("n_features", "RFE")], g.loc[m, ("n_features", "Full")]
    d_full = g.loc[m, ("macro_f1", "FARI")] - g.loc[m, ("macro_f1", "Full")]
    d_rfe = g.loc[m, ("macro_f1", "FARI")] - g.loc[m, ("macro_f1", "RFE")]
    p_full = t[(t.model == m) & (t.A == "FARI") & (t.B == "Full")].iloc[0]
    p_rfe = t[(t.model == m) & (t.A == "FARI") & (t.B == "RFE")].iloc[0]
    check(f"V3-{m}", "FARI keeps fewer features than Full", nf < nu, f"FARI {nf:.1f} vs Full {nu:.0f} (RFE {nr:.1f})")
    check(f"V4-{m}", f"FARI non-inferior to Full (dF1 > -{a.margin})", d_full > -a.margin,
          f"dF1={d_full:+.4f}, Holm p={p_full.p_holm:.3f}, delta={p_full.cliffs_delta:+.2f}")
    check(f"V5-{m}", f"FARI non-inferior to RFE (dF1 > -{a.margin})", d_rfe > -a.margin,
          f"dF1={d_rfe:+.4f}, Holm p={p_rfe.p_holm:.3f}, delta={p_rfe.cliffs_delta:+.2f}")
# V6 bootstrap non-inferiority of the paired outer-fold macro-F1 difference, Holm across the whole family
fam = []
for m in sorted(f.model.unique()):
    for b in ("Full", "RFE"):
        xa = f[(f.model == m) & (f.condition == "FARI")].sort_values("fold")
        xb = f[(f.model == m) & (f.condition == b)].sort_values("fold")
        if list(xa.fold) != list(xb.fold) or len(xa) < 5:
            rows.append((f"V6-{m}-{b}", "paired folds available (>= 5)", "FAIL", f"folds FARI={len(xa)}, {b}={len(xb)}")); continue
        r = bootstrap_noninferiority(xa.macro_f1.values - xb.macro_f1.values, a.margin, a.alpha, a.boot_B,
                                     np.random.default_rng(a.seed + len(fam)))
        fam.append((m, b, r))
if fam:
    adj = holm_adjust([r["p"] for _, _, r in fam])
    ni = []
    for (m, b, r), pa in zip(fam, adj):
        ok = pa < a.alpha
        ni.append(dict(model=m, comparator=b, K=r["K"], mean_diff=r["mean_diff"], boot_lower=r["lower"], t_lower=r["t_lower"],
                       margin=a.margin, alpha=a.alpha, boot_B=a.boot_B, p_boot=r["p"], p_holm=pa, non_inferior=ok))
        check(f"V6-{m}-{b}", f"bootstrap non-inferiority of FARI vs {b} (margin {a.margin}, Holm-adjusted p < {a.alpha})", ok,
              f"mean dF1={r['mean_diff']:+.4f}, one-sided {100*(1-a.alpha):.0f}% lower bound={r['lower']:+.4f} (t-bound {r['t_lower']:+.4f}), \
Holm p={pa:.4f}, K={r['K']}")
    pd.DataFrame(ni).to_csv(os.path.join(a.results, "noninferiority_bootstrap.csv"), index=False)
out = pd.DataFrame(rows, columns=["id", "criterion", "verdict", "detail"])
pd.set_option("display.width", 220, "display.max_colwidth", 90)
print(out.to_string(index=False))
out.to_csv(os.path.join(a.results, "claim_validation.csv"), index=False)
sys.exit(1 if (out.verdict == "FAIL").any() else 0)
