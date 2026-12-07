# FARI nested-CV pipeline

Files: `fari.py` (eta2_H, Cliff's delta, MI, VIF, FARI), `run_nested_cv.py` (10x5 nested CV; RF/XGB/LGBM/LR x Full/RFE/FARI; Wilcoxon + Holm + Cliff's delta on fold scores).

Install: `pip install numpy pandas scipy scikit-learn xgboost lightgbm joblib`

Smoke test (synthetic data, NOT for the paper):
`python run_nested_cv.py --synthetic --quick --outer 3 --inner 2 --jobs 3 --out results_smoke`

Real run (dataset [5] CSV, numeric features + label column):
`python run_nested_cv.py --data urls.csv --label type --outer 10 --inner 5 --jobs 5 --out results/`

Outputs: fold_results.csv, summary.csv, stat_tests_holm.csv, fari_audit_per_fold.csv, fari_selection_frequency.csv, kw_holm_summary.csv, feature_delta_ci.csv, run_config.json

Implementation choices to state in the paper:
- FARI = eta2_H * mean|delta| * MI / ln(1+VIF), computed on training data only.
- FARI is percentile-rank scaled to (0,1] inside each training partition so tau in {0.1..0.9} is meaningful (`--fari-scale minmax` available; it kept only ~3/20 features in the smoke test).
- RFE baseline: RF estimator, fixed 50% of features, training data only.
- Hyper-parameters: small grid per model, tuned in the inner 5-fold loop; tau chosen on inner-fold macro-F1.
- FARI/RFE audits use at most --max-audit rows (default 50,000) for speed.
- Wilcoxon over only 10 outer folds has a minimum p of ~0.002; report Cliff's delta alongside.

## Kruskal-Wallis Holm p-values and Cliff's delta bootstrap CIs

New options: `--alpha 0.05`, `--ci-level 0.95`, `--boot-B 2000` (fold-score comparisons), `--feature-boot-B 1000`, `--ci-cap 5000`, `--no-feature-ci`.

| Output | Content |
|---|---|
| `fari_audit_per_fold.csv` | adds `KW_H`, `KW_p`, `KW_log10p`, `KW_p_holm`, `KW_sig_holm` per feature and outer fold |
| `kw_holm_summary.csv` | per feature: mean H, mean eta2_H, median log10 p, worst-case Holm p, number and fraction of folds significant |
| `stat_tests_holm.csv` | adds `mean_diff_ci_*` (paired bootstrap over folds) and `cliffs_delta_ci_*` (two-sample bootstrap), plus `ci_level`, `boot_B` |
| `feature_delta_ci.csv` | per feature and class pair: delta with CI, plus a `mean_abs` row (the mean|delta| used in FARI) |
| `run_config.json` | alpha, CI level, B, seed, class-code to label map: use it to fill the TBD items in the paper |

Implementation choices to state in the paper:
- KW Holm family = the p features within one outer fold, tested on that fold's training audit rows (at most `--max-audit`). Fold-level Holm is not pooled across folds.
- With tens of thousands of rows, raw KW p-values underflow to 0 and nearly every feature is significant. Rely on eta2_H for importance; `KW_log10p` stays finite.
- Fold-score CIs: percentile bootstrap. delta resamples the two 10-fold score vectors independently (consistent with the existing unpaired delta); the mean difference resamples folds as pairs. With 10 folds these CIs are wide and approximate.
- Per-feature delta CIs are descriptive: computed once on the full dataset, each class capped at `--ci-cap` rows (random subsample), percentile bootstrap within class. They do not influence selection, so no leakage. The CI describes the capped subsample, not the full class.
- Percentile CI coverage in small samples can fall below nominal (about 0.90 vs 0.95 in the repository's check, n = 100 per group, B = 200). Report B and level.
- Runtime: about 8 s per feature at B = 1000 (about 2 min for 65 features on 5 jobs).

Tests: `python test_ci_holm.py` (14 unit tests: fast delta equals Mann-Whitney delta, KW equals scipy, Holm known values and monotonicity, CI contains the point estimate, narrows with n, widens with level, reproducible).
