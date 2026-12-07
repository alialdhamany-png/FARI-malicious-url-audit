# FARI: Feature Audit and Redundancy Index

Code, validation tests and reduced-run outputs for the manuscript
"Beyond the Black Box: A Non-Parametric Statistical Audit Framework and Feature
Redundancy Index (FARI) for Malicious URL Threat Intelligence".

FARI(X_i) = eta2_H * mean|delta| * MI / ln(1 + VIF), computed on training data only.

## Layout

| Folder | Content |
|---|---|
| `fari_pipeline/` | `fari.py` (eta2_H, Cliff's delta, MI, VIF, FARI) and `run_nested_cv.py` (nested CV; RF, XGBoost, LightGBM, LR; Full / RFE / FARI; Wilcoxon + Holm + Cliff's delta with bootstrap CIs) |
| `validation/` | Unit tests, mutation check and `validate_real_data.py` (claim checks V1-V6, incl. bootstrap non-inferiority) |
| `real_results_reduced/` | Outputs of the reduced run reported in the manuscript, `make_subsample.py`, run log |

## Data

Not redistributed (CC BY-NC-SA 4.0). Download "Malicious URL Detection Dataset (Enhanced 2026)":
Kaggle slug `moutasmtamimi/malicious-url-detection-dataset-enhanced-2026`, file `final_dataset_with_all_features.csv`
(651,000 rows, 64 feature columns + `label`; 0 benign, 1 defacement, 2 phishing, 3 malware).
The file contains 13 exact duplicate feature columns and 200,930 duplicate rows (30.9%); the run used it as distributed.

## Install

    pip install -r requirements.txt

## Reproduce the reduced run (results reported in the manuscript)

    python real_results_reduced/make_subsample.py --raw final_dataset_with_all_features.csv --out urls_40k.csv
    python fari_pipeline/run_nested_cv.py --data urls_40k.csv --label label --outer 5 --inner 3 \
        --quick --jobs 5 --max-audit 20000 --feature-boot-B 500 --seed 42 --out results_40k
    python validation/validate_real_data.py --results results_40k --margin 0.01 --outer 5 --boot-B 10000

Set `OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1` if the scikit-learn import hangs.
The subsample script reproduces the 40,000-row file byte-for-byte (seed 42, two-stage stratified 651k -> 100k -> 40k).

## Important

- The reported numbers come from a **reduced run** (N = 40,000; 5 outer x 3 inner folds; 50 trees), not the full 10 x 5 protocol on 651,000 rows. Run the full protocol with `--outer 10 --inner 5` and no `--quick`.
- With 5 outer folds the minimum two-sided Wilcoxon p is 0.0625.
- The non-inferiority margin 0.01 in `validate_real_data.py` is an assumed value, not a literature-derived one.
- No synthetic or smoke-test output is included.

## Tests

    python -m unittest discover -s validation -p "test_*.py"
    python -m unittest fari_pipeline.test_ci_holm

## License

Code: MIT. Outputs in `real_results_reduced/` are derived statistics from a CC BY-NC-SA 4.0 dataset.
