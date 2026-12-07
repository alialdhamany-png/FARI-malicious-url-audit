"""FARI components, computed on a TRAINING partition only (leak-proof)."""
import numpy as np
from scipy import stats
from sklearn.feature_selection import mutual_info_classif


def kw_test(x, y):
    """Kruskal-Wallis across the classes of y.
    Returns (H, p, log10_p, eta2_H) with eta2_H = (H - k + 1) / (N - k), floored at 0.
    A constant feature gives H = 0, p = 1. log10_p is computed from the chi-square
    log-survival function, so it stays finite when the raw p-value underflows to 0."""
    groups = [x[y == c] for c in np.unique(y)]
    k, n = len(groups), len(x)
    if np.ptp(x) == 0:
        return 0.0, 1.0, 0.0, 0.0
    h = float(stats.kruskal(*groups).statistic)
    logp = float(stats.chi2.logsf(h, k - 1))
    p = float(np.exp(logp))
    return h, p, logp / np.log(10.0), float(max((h - k + 1) / (n - k), 0.0))


def eta2_h(x, y):
    """eta^2_H from Kruskal-Wallis: (H - k + 1) / (N - k), floored at 0."""
    return kw_test(x, y)[3]


def holm(p):
    """Holm step-down adjusted p-values (controls the family-wise error rate)."""
    p = np.asarray(p, dtype=float)
    m = len(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(np.argsort(p, kind="stable")):
        run = max(run, (m - r) * p[i])
        adj[i] = min(run, 1.0)
    return adj


def cliff_delta(a, b):
    """Cliff's delta via Mann-Whitney U: delta = 2U/(n1*n2) - 1 (exact, O(n log n))."""
    if np.ptp(np.concatenate([a, b])) == 0:
        return 0.0
    u = stats.mannwhitneyu(a, b, alternative="two-sided", method="asymptotic").statistic
    return 2.0 * u / (len(a) * len(b)) - 1.0


def mean_abs_cliff(x, y, rng, cap=5000):
    classes = np.unique(y)
    vals = []
    for i in range(len(classes)):
        for j in range(i + 1, len(classes)):
            a, b = x[y == classes[i]], x[y == classes[j]]
            if len(a) > cap: a = rng.choice(a, cap, replace=False)
            if len(b) > cap: b = rng.choice(b, cap, replace=False)
            vals.append(abs(cliff_delta(a, b)))
    return float(np.mean(vals))


def cliff_delta_fast(a, b):
    """Cliff's delta = P(a > b) - P(a < b), O((n+m) log m) via sorting + searchsorted.
    Identical to cliff_delta (checked in the unit test) and fast enough to bootstrap."""
    bs = np.sort(b)
    gt = np.searchsorted(bs, a, side="left").sum()                    # pairs with a > b
    lt = (len(b) - np.searchsorted(bs, a, side="right")).sum()        # pairs with a < b
    return float(gt - lt) / (len(a) * len(b))


def _pct_ci(v, level):
    lo = (1.0 - level) / 2.0 * 100.0
    return float(np.percentile(v, lo)), float(np.percentile(v, 100.0 - lo))


def bootstrap_delta_ci(a, b, B=2000, level=0.95, rng=None):
    """Percentile bootstrap CI for Cliff's delta of two independent samples.
    Each replicate resamples a and b separately, with replacement, to their own sizes."""
    rng = np.random.default_rng(0) if rng is None else rng
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = np.empty(B)
    for i in range(B):
        d[i] = cliff_delta_fast(rng.choice(a, len(a)), rng.choice(b, len(b)))
    lo, hi = _pct_ci(d, level)
    return cliff_delta_fast(a, b), lo, hi


def bootstrap_mean_diff_ci(xa, xb, B=2000, level=0.95, rng=None):
    """Percentile CI for the mean of paired differences (resamples folds as pairs)."""
    rng = np.random.default_rng(0) if rng is None else rng
    d = np.asarray(xa, float) - np.asarray(xb, float)
    idx = rng.integers(0, len(d), size=(B, len(d)))
    lo, hi = _pct_ci(d[idx].mean(axis=1), level)
    return float(d.mean()), lo, hi


def feature_delta_ci(x, y, B=1000, level=0.95, cap=5000, seed=0):
    """Per-feature bootstrap CIs for the pairwise Cliff's delta and for mean|delta|.
    Each class is capped at `cap` rows (random subsample without replacement, as in
    mean_abs_cliff); each replicate then resamples every class with replacement, so one
    replicate gives all pairwise deltas and the mean|delta| together.
    Returns a list of dicts: one per class pair plus one 'mean_abs' summary row."""
    rng = np.random.default_rng(seed)
    classes = np.unique(y)
    parts = []
    for c in classes:
        v = x[y == c]
        parts.append(rng.choice(v, cap, replace=False) if len(v) > cap else v)
    pairs = [(i, j) for i in range(len(classes)) for j in range(i + 1, len(classes))]
    point = np.array([cliff_delta_fast(parts[i], parts[j]) for i, j in pairs])
    if np.ptp(x) == 0:
        reps = np.zeros((B, len(pairs)))
    else:
        reps = np.empty((B, len(pairs)))
        for r in range(B):
            res = [rng.choice(p_, len(p_)) for p_ in parts]
            srt = [np.sort(v) for v in res]
            for q, (i, j) in enumerate(pairs):
                gt = np.searchsorted(srt[j], res[i], side="left").sum()
                lt = (len(res[j]) - np.searchsorted(srt[j], res[i], side="right")).sum()
                reps[r, q] = float(gt - lt) / (len(res[i]) * len(res[j]))
    rows = []
    for q, (i, j) in enumerate(pairs):
        lo, hi = _pct_ci(reps[:, q], level)
        rows.append(dict(class_a=int(classes[i]), class_b=int(classes[j]), delta=float(point[q]),
                         ci_low=lo, ci_high=hi, n_a=len(parts[i]), n_b=len(parts[j])))
    m = np.abs(reps).mean(axis=1)
    lo, hi = _pct_ci(m, level)
    rows.append(dict(class_a="all", class_b="all", delta=float(np.abs(point).mean()),
                     ci_low=lo, ci_high=hi, n_a=sum(len(p_) for p_ in parts), n_b=np.nan))
    return rows


import os
VIF_SHRINK = float(os.environ.get("FARI_VIF_SHRINK", "0.01"))


def vif_all(X, w=None):
    """Ridge-regularised VIF. The correlation matrix R is shrunk toward the identity,
    R_w = (1 - w) R + w I  (w = VIF_SHRINK, default 0.01), and VIF_i = diag(inv(R_w))_i.
    R_w is positive definite for any w > 0, so no pseudo-inverse is needed; an exact copy of a
    column receives VIF ~ 1/(2w) (about 50 at w = 0.01) instead of 1.0, and every VIF is
    bounded above by 1/w. Independent columns keep VIF = 1. Constant columns get VIF = 1."""
    w = VIF_SHRINK if w is None else w
    sd = X.std(axis=0)
    keep = sd > 0
    vif = np.full(X.shape[1], 1.0)
    if keep.sum() > 1:
        corr = np.corrcoef(X[:, keep], rowvar=False)
        rw = (1.0 - w) * corr + w * np.eye(corr.shape[0])
        vif[keep] = np.clip(np.diag(np.linalg.inv(rw)), 1.0, 1.0 / w)
    return vif


def fari_scores(X, y, seed=0, max_n=50000, scale="rank"):
    """FARI(X_i) = eta2_H * mean|delta| * MI / ln(1 + VIF). Min-max scaled to [0,1]
    across features so that tau in {0.1,...,0.9} is meaningful."""
    rng = np.random.default_rng(seed)
    if len(X) > max_n:                      # stratified-ish subsample for speed
        idx = rng.choice(len(X), max_n, replace=False)
        X, y = X[idx], y[idx]
    p = X.shape[1]
    kw = np.array([kw_test(X[:, i], y) for i in range(p)])          # columns: H, p, log10 p, eta2_H
    eta = kw[:, 3]
    dlt = np.array([mean_abs_cliff(X[:, i], y, rng) for i in range(p)])
    mi = mutual_info_classif(X, y, random_state=seed)
    vif = vif_all(X)
    raw = eta * dlt * mi / np.log1p(vif)
    if scale == "rank":      # percentile rank in (0,1]: tau=0.1 keeps ~90% of features, tau=0.9 keeps ~10%
        score = stats.rankdata(raw, method="average") / len(raw)
    elif scale == "minmax" and raw.max() > raw.min():
        score = (raw - raw.min()) / (raw.max() - raw.min())
    else:
        score = raw
    return score, dict(eta2_H=eta, mean_abs_cliff=dlt, MI=mi, VIF=vif, raw=raw,
                       KW_H=kw[:, 0], KW_p=kw[:, 1], KW_log10p=kw[:, 2])
