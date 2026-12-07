s = open("fari.py").read()
old = s[s.index("def vif_all(X):"):s.index("def fari_scores")]
new = '''import os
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


'''
open("fari.py","w").write(s.replace(old,new))
