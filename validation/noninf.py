"""Bootstrap non-inferiority test for paired outer-fold scores (used by validate_real_data.py).

H0: mean(A - B) <= -margin   (A is worse than B by at least the margin)
H1: mean(A - B) >  -margin   (A is non-inferior to B)
The paired differences d_k = A_k - B_k over the K outer folds are resampled with replacement (folds as units).
  lower : one-sided (1 - alpha) percentile lower bound of the bootstrap mean difference
  p     : one-sided bootstrap p-value, (1 + #{mean* <= -margin}) / (B + 1)   (percentile inversion of the bound)
  t_lower : paired-t one-sided lower bound, reported only as a sensitivity check (K is small)
"""
import numpy as np
from scipy import stats


def bootstrap_noninferiority(d, margin, alpha=0.05, B=10000, rng=None):
    if margin <= 0: raise ValueError("margin must be > 0")
    rng = np.random.default_rng(0) if rng is None else rng
    d = np.asarray(d, float); K = len(d)
    if K < 2: raise ValueError("need at least 2 paired folds")
    bm = d[rng.integers(0, K, size=(B, K))].mean(axis=1)
    lower = float(np.percentile(bm, 100.0 * alpha))
    p = float((1 + np.sum(bm <= -margin)) / (B + 1))
    sd = d.std(ddof=1)
    t_lower = float(d.mean() - stats.t.ppf(1 - alpha, K - 1) * sd / np.sqrt(K))
    return dict(mean_diff=float(d.mean()), lower=lower, p=p, t_lower=t_lower, K=K)


def holm_adjust(p):
    """Holm step-down adjusted p-values (monotone, capped at 1)."""
    p = np.asarray(p, float); m = len(p); order = np.argsort(p)
    adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * p[i]); adj[i] = min(1.0, run)
    return adj
