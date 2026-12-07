"""Mutation check: the leakage test must FAIL if the pipeline audits on ALL rows (i.e. the test has teeth)."""
import os, sys, types, unittest
for v in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS"): os.environ.setdefault(v,"1")
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "fari_pipeline"))
import numpy as np, test_fari_claims as T, run_nested_cv as rnc, fari
orig = fari.fari_scores
FULL = {}
def leaky_scores(X, y, seed=0, max_n=50000, scale="rank"):
    return orig(FULL["X"], FULL["y"], seed, max_n, scale)      # LEAK: ignores the training partition
real_run_fold = rnc.run_fold
def wrapped(k, tr, te, X, y, feat, args):
    FULL["X"], FULL["y"] = X, y
    return real_run_fold(k, tr, te, X, y, feat, args)
rnc.fari_scores = leaky_scores; rnc.run_fold = wrapped
suite = unittest.TestSuite([T.B_Leakage("test_outer_test_fold_cannot_influence_selection")])
res = unittest.TextTestRunner(verbosity=0).run(suite)
print("MUTATION CAUGHT" if not res.wasSuccessful() else "MUTATION NOT CAUGHT (test is vacuous)")
