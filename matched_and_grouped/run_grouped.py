#!/usr/bin/env python3
"""Nested CV (K outer x J inner) for RF/XGB/LGBM/LR under Full / RFE / FARI feature sets.
All auditing (eta2_H, Cliff's delta, MI, VIF, FARI, tau, RFE, hyper-parameters) runs on training data only.
Usage:
  python run_nested_cv.py --data urls.csv --label type --outer 10 --inner 5 --out results/
  python run_nested_cv.py --synthetic --quick --out results_smoke/      # smoke test
"""
import argparse, json, os, time, warnings
for _v in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")   # avoid BLAS oversubscription inside parallel folds
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import clone
from sklearn.datasets import make_classification
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import RFE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import StratifiedKFold, GridSearchCV, StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from fari import (fari_scores, cliff_delta, holm, bootstrap_delta_ci, bootstrap_mean_diff_ci,
                  feature_delta_ci)

warnings.filterwarnings("ignore")
TAUS = [round(t, 1) for t in np.arange(0.1, 1.0, 0.1)]


def models(seed, quick):
    from xgboost import XGBClassifier
    from lightgbm import LGBMClassifier
    ne = 50 if quick else 200
    return {
        "RF": (RandomForestClassifier(n_estimators=ne, n_jobs=4, random_state=seed),
               {"max_depth": [None, 20]}),
        "XGB": (XGBClassifier(n_estimators=ne, tree_method="hist", n_jobs=4, random_state=seed, verbosity=0),
                {"max_depth": [4, 8]}),
        "LGBM": (LGBMClassifier(n_estimators=ne, n_jobs=4, random_state=seed, verbose=-1),
                 {"num_leaves": [31, 63]}),
        "LR": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)),
               {"logisticregression__C": [0.1, 1.0]}),
    }


def tune_fit(est, grid, X, y, inner, seed):
    gs = GridSearchCV(est, grid, cv=StratifiedKFold(inner, shuffle=True, random_state=seed),
                      scoring="f1_macro", n_jobs=1)
    gs.fit(X, y)
    return gs.best_estimator_


def pick_tau(est, X, y, inner, seed, max_n, scale):
    """Inner loop: choose tau maximising mean macro-F1 on validation folds.
    FARI is recomputed inside every inner-training split."""
    skf = StratifiedKFold(inner, shuffle=True, random_state=seed)
    scores = {t: [] for t in TAUS}
    for tr, va in skf.split(X, y):
        s, _ = fari_scores(X[tr], y[tr], seed, max_n, scale)
        for t in TAUS:
            cols = np.where(s >= t)[0]
            if len(cols) == 0:
                scores[t].append(0.0); continue
            m = clone(est).fit(X[tr][:, cols], y[tr])
            scores[t].append(f1_score(y[va], m.predict(X[va][:, cols]), average="macro"))
    return max(TAUS, key=lambda t: np.mean(scores[t]))


def run_fold(k, tr, te, X, y, feat, args):
    Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
    out, sel_rows = [], []
    fari_s, comps = fari_scores(Xtr, ytr, args.seed + k, args.max_audit, args.fari_scale)   # outer-train audit
    base = models(args.seed + k, args.quick)
    for name, (est, grid) in base.items():
        # --- condition (i): Full
        conds = {"Full": (np.arange(X.shape[1]), None)}
        # --- condition (ii): RFE (fixed 50% of features, estimator = RF; training data only)
        rfe = RFE(RandomForestClassifier(n_estimators=30, n_jobs=4, random_state=args.seed + k),
                  n_features_to_select=max(1, X.shape[1] // 2), step=0.2).fit(
            Xtr[: args.max_audit], ytr[: args.max_audit])
        conds["RFE"] = (np.where(rfe.support_)[0], None)
        # --- condition (iii): FARI with tau tuned in inner loop
        tau = pick_tau(est, Xtr, ytr, args.inner, args.seed + k, args.max_audit, args.fari_scale)
        cols = np.where(fari_s >= tau)[0]
        if len(cols) == 0: cols = np.array([int(np.argmax(fari_s))])
        conds["FARI"] = (cols, tau)
        for cname, (cols, tau_) in conds.items():
            m = tune_fit(est, grid, Xtr[:, cols], ytr, args.inner, args.seed + k)
            pred = m.predict(Xte[:, cols])
            out.append(dict(fold=k, model=name, condition=cname, n_features=len(cols), tau=tau_,
                            macro_f1=f1_score(yte, pred, average="macro"),
                            macro_precision=precision_score(yte, pred, average="macro", zero_division=0),
                            macro_recall=recall_score(yte, pred, average="macro", zero_division=0)))
            if cname == "FARI" and name == "RF":
                sel_rows += [dict(fold=k, feature=feat[i]) for i in cols]
    audit = pd.DataFrame({"feature": feat, "fold": k, "FARI": fari_s, **comps})
    # Kruskal-Wallis: Holm step-down across the p features of THIS fold's training audit
    audit["KW_p_holm"] = holm(audit["KW_p"].values)
    audit["KW_sig_holm"] = audit["KW_p_holm"] < args.alpha
    return out, sel_rows, audit


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data"); ap.add_argument("--label", default="type")
    ap.add_argument("--synthetic", action="store_true")
    ap.add_argument("--outer", type=int, default=10); ap.add_argument("--inner", type=int, default=5)
    ap.add_argument("--max-audit", type=int, default=50000, help="max rows used for FARI/RFE audit")
    ap.add_argument("--fari-scale", choices=["rank", "minmax"], default="rank")
    ap.add_argument("--quick", action="store_true"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--jobs", type=int, default=5); ap.add_argument("--out", default="results")
    ap.add_argument("--alpha", type=float, default=0.05, help="significance level for Holm decisions")
    ap.add_argument("--ci-level", type=float, default=0.95, help="bootstrap CI level (percentile method)")
    ap.add_argument("--boot-B", type=int, default=2000, help="bootstrap replicates, fold-score comparisons")
    ap.add_argument("--feature-boot-B", type=int, default=1000, help="bootstrap replicates, per-feature delta CIs")
    ap.add_argument("--ci-cap", type=int, default=5000, help="max rows per class in per-feature delta CIs")
    ap.add_argument("--no-feature-ci", action="store_true", help="skip the per-feature delta CIs")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    if args.synthetic:
        n = 4000 if args.quick else 20000
        Xa, ya = make_classification(n, 20, n_informative=8, n_redundant=6, n_classes=4,
                                     weights=[.66, .15, .14, .05], random_state=args.seed)
        feat = [f"f{i}" for i in range(Xa.shape[1])]; X, y = Xa, ya
    else:
        df = pd.read_csv(args.data)
        y, uniq = pd.factorize(df[args.label])
        class_labels = {int(i): str(u) for i, u in enumerate(uniq)}
        Xdf = df.drop(columns=[args.label]).select_dtypes("number")
        feat, X = list(Xdf.columns), Xdf.values.astype(float)
    if args.synthetic:
        class_labels = {int(c): str(c) for c in np.unique(y)}
    print(f"N={len(X)}  p={X.shape[1]}  classes={np.bincount(y)}")
    brng = np.random.default_rng(args.seed + 10_000)      # bootstrap RNG, independent of the CV RNG

    # duplicate-aware outer split: rows with identical feature vectors form one group and never straddle folds
    groups = pd.util.hash_pandas_object(pd.DataFrame(X), index=False).values
    print(f"duplicate groups: {len(np.unique(groups))} unique feature vectors of {len(groups)} rows")
    skf = StratifiedGroupKFold(args.outer, shuffle=True, random_state=args.seed)
    t0 = time.time()
    res = Parallel(n_jobs=args.jobs)(delayed(run_fold)(k, tr, te, X, y, feat, args)
                                     for k, (tr, te) in enumerate(skf.split(X, y, groups)))
    rows = [r for o, _, _ in res for r in o]
    folds = pd.DataFrame(rows); folds.to_csv(f"{args.out}/fold_results.csv", index=False)
    audit_all = pd.concat([a for _, _, a in res])
    audit_all.to_csv(f"{args.out}/fari_audit_per_fold.csv", index=False)
    kws = (audit_all.groupby("feature", sort=False)
           .agg(mean_KW_H=("KW_H", "mean"), mean_eta2_H=("eta2_H", "mean"),
                median_log10_p_raw=("KW_log10p", "median"), max_p_holm=("KW_p_holm", "max"),
                folds_significant=("KW_sig_holm", "sum"), n_folds=("fold", "nunique")))
    kws["frac_folds_significant"] = kws.folds_significant / kws.n_folds
    kws["significant_all_folds"] = kws.folds_significant == kws.n_folds
    kws.sort_values("mean_eta2_H", ascending=False).to_csv(f"{args.out}/kw_holm_summary.csv")
    sel = pd.DataFrame([s for _, ss, _ in res for s in ss])
    if len(sel):
        (sel.groupby("feature").size().div(args.outer).rename("selection_frequency")
            .sort_values(ascending=False).to_csv(f"{args.out}/fari_selection_frequency.csv"))

    # ---- summary: mean +/- sd across outer folds
    summ = (folds.groupby(["model", "condition"])[["macro_f1", "macro_precision", "macro_recall", "n_features"]]
            .agg(["mean", "std"]).round(4))
    summ.to_csv(f"{args.out}/summary.csv")

    # ---- paired Wilcoxon (over outer folds) + Holm (FWER) + Cliff's delta
    tests = []
    for m in folds.model.unique():
        for a, b in [("FARI", "Full"), ("FARI", "RFE"), ("RFE", "Full")]:
            xa = folds[(folds.model == m) & (folds.condition == a)].sort_values("fold").macro_f1.values
            xb = folds[(folds.model == m) & (folds.condition == b)].sort_values("fold").macro_f1.values
            try: p = stats.wilcoxon(xa, xb).pvalue
            except ValueError: p = 1.0
            d, d_lo, d_hi = bootstrap_delta_ci(xa, xb, args.boot_B, args.ci_level, brng)
            md, md_lo, md_hi = bootstrap_mean_diff_ci(xa, xb, args.boot_B, args.ci_level, brng)
            tests.append(dict(model=m, A=a, B=b, mean_diff=md, mean_diff_ci_low=md_lo, mean_diff_ci_high=md_hi,
                              cliffs_delta=d, cliffs_delta_ci_low=d_lo, cliffs_delta_ci_high=d_hi, p_raw=p))
    t = pd.DataFrame(tests)
    t["p_holm"] = holm(t.p_raw.values)                  # Holm step-down across all tests
    t["significant_holm"] = t.p_holm < args.alpha
    t["ci_level"] = args.ci_level; t["boot_B"] = args.boot_B
    t.round(4).to_csv(f"{args.out}/stat_tests_holm.csv", index=False)
    # ---- per-feature Cliff's delta bootstrap CIs (descriptive, full dataset; does NOT feed selection)
    if not args.no_feature_ci:
        t1 = time.time()
        per = Parallel(n_jobs=args.jobs)(delayed(feature_delta_ci)(X[:, i], y, args.feature_boot_B,
                                                                   args.ci_level, args.ci_cap, args.seed + i)
                                         for i in range(X.shape[1]))
        fd = pd.DataFrame([dict(feature=feat[i], **r) for i, rows_ in enumerate(per) for r in rows_])
        fd["ci_excludes_zero"] = (fd.ci_low > 0) | (fd.ci_high < 0)
        fd["ci_level"] = args.ci_level; fd["boot_B"] = args.feature_boot_B
        fd.round(4).to_csv(f"{args.out}/feature_delta_ci.csv", index=False)
        print(f"feature delta CIs done in {time.time()-t1:.0f}s")
    cfg = {k_: v for k_, v in vars(args).items()}
    cfg.update(n_rows=int(len(X)), n_features=int(X.shape[1]), class_labels=class_labels,
               ci_method="percentile bootstrap", kw_holm_family="features within each outer fold")
    json.dump(cfg, open(f"{args.out}/run_config.json", "w"), indent=2)
    print(summ.to_string()); print(t.round(4).to_string(index=False))
    print(f"done in {time.time()-t0:.0f}s -> {args.out}/")


if __name__ == "__main__":
    main()
