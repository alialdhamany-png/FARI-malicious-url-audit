# FARI claim validation

Run order (always set thread limits; the machine hangs on sklearn imports otherwise):

    export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
    python test_fari_claims.py          # 14 offline tests (about 45 s), layers A-D
    python mutation_check.py            # proves the leakage test fails when a leak is injected
    # real data (evidence for the paper):
    python ../fari_pipeline/run_nested_cv.py --data urls.csv --label type --outer 10 --inner 5 --out results/
    python validate_real_data.py --results results/ --margin 0.01 --data urls.csv --label type

Layers A-D use synthetic or reference data: they validate the method and the implementation, not the paper's numbers.
`--margin` is the non-inferiority margin; the manuscript does not state one, so choose and report it before running.

## V6: bootstrap non-inferiority (validate_real_data.py + noninf.py)

    python validate_real_data.py --results results/ --margin 0.01 --alpha 0.05 --boot-B 10000 --seed 42
    python test_noninferiority.py       # 8 unit tests for the bootstrap test and the Holm adjustment

For each model (RF, XGB, LGBM, LR) and each comparator (Full, RFE), the paired outer-fold macro-F1 differences d_k = FARI_k - comparator_k are resampled with replacement (folds are the resampling unit).
H0: mean(d) <= -margin; H1: mean(d) > -margin. The one-sided bootstrap p-value is (1 + #{mean* <= -margin}) / (B + 1).
The 8 p-values form one Holm family; criterion `V6-<model>-<comparator>` passes iff the Holm-adjusted p < `--alpha` (one-sided).
The detail column also shows the mean difference, the one-sided (1 - alpha) percentile lower bound and a paired-t lower bound (sensitivity only).
Output: `noninferiority_bootstrap.csv` (one row per test) next to `claim_validation.csv`.

Caveats:
- `--margin` is not stated in the manuscript. Choose it and justify it before looking at the results; do not tune it afterwards.
- With K = 10 outer folds the percentile bootstrap can under-cover (simulation: about 0.90 against a nominal 0.95 at B = 200), and fold scores share training data, so the folds are not independent. Read the t-bound next to the bootstrap bound, and treat borderline results with caution.
- V6 fails when fewer than 5 paired folds exist (for example a 3-fold smoke run).
- Results from synthetic or smoke runs are not evidence for the paper (see V1).
