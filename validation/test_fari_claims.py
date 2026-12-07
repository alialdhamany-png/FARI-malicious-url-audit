"""Validation suite for the claims of the FARI manuscript.

Layer A  Statistical components vs independent reference implementations.
Layer B  Leakage claim: audit/selection uses training rows only (exact invariance test),
         and a negative control on pure noise (leak-proof ~ chance, leaky pipeline inflated).
Layer C  FARI behaviour claim on synthetic data with KNOWN ground truth
         (independent signal > redundant signal > noise; subset keeps macro-F1 with fewer features).
Layer D  Arithmetic of the dataset description in the paper.

Layers A-D run offline. They do NOT replace the real-data run (see validate_real_data.py).
Run:  python test_fari_claims.py
"""
import os, sys, itertools, unittest, types
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "fari_pipeline"))
import numpy as np, pandas as pd
from scipy import stats
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.outliers_influence import variance_inflation_factor
import fari

TOL = 1e-9


# ------------------------------------------------------------------ Layer A
class A_Components(unittest.TestCase):
    def test_eta2_H_formula(self):
        rng = np.random.default_rng(0)
        y = rng.integers(0, 4, 800); x = rng.normal(size=800) + 0.4 * y
        groups = [x[y == c] for c in range(4)]
        H = stats.kruskal(*groups).statistic
        self.assertAlmostEqual(fari.eta2_h(x, y), (H - 4 + 1) / (800 - 4), places=12)

    def test_eta2_H_range_and_null(self):
        rng = np.random.default_rng(1)
        y = rng.integers(0, 4, 4000)
        null = np.mean([fari.eta2_h(rng.normal(size=4000), y) for _ in range(30)])
        strong = fari.eta2_h(y + 0.05 * rng.normal(size=4000), y)
        self.assertLess(null, 0.002)                 # ~0 under H0
        self.assertTrue(0.8 < strong <= 1.0)         # near 1 for near-perfect separation
        self.assertEqual(fari.eta2_h(np.ones(4000), y), 0.0)   # constant feature

    def test_cliff_delta_bruteforce(self):
        rng = np.random.default_rng(2)
        a, b = rng.normal(0.5, 1, 60), rng.normal(0, 1, 75)
        brute = (sum(ai > bj for ai in a for bj in b) - sum(ai < bj for ai in a for bj in b)) / (len(a) * len(b))
        self.assertAlmostEqual(fari.cliff_delta(a, b), brute, places=10)
        self.assertAlmostEqual(fari.cliff_delta(b, a), -brute, places=10)       # antisymmetry
        self.assertAlmostEqual(fari.cliff_delta(a, a.copy()), 0.0, places=10)   # identical samples

    def test_cliff_delta_ties(self):
        a = np.array([1, 1, 2, 2, 3.]); b = np.array([1, 2, 2, 3, 3.])
        brute = (sum(ai > bj for ai in a for bj in b) - sum(ai < bj for ai in a for bj in b)) / 25
        self.assertAlmostEqual(fari.cliff_delta(a, b), brute, places=10)

    def test_vif_matches_statsmodels(self):
        rng = np.random.default_rng(3)
        Z = rng.normal(size=(500, 5)); Z[:, 4] = Z[:, 0] + 0.3 * rng.normal(size=500)
        ref = [variance_inflation_factor(np.column_stack([np.ones(500), Z]), i + 1) for i in range(5)]
        np.testing.assert_allclose(fari.vif_all(Z), ref, rtol=1e-6)

    def test_holm_matches_reference(self):
        p = np.array([0.001, 0.04, 0.03, 0.2, 0.0004, 0.5])
        order = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
        for r, i in enumerate(order):                      # same step-down code as run_nested_cv.py
            run = max(run, (m - r) * p[i]); adj[i] = min(run, 1.0)
        np.testing.assert_allclose(adj, multipletests(p, method="holm")[1], atol=TOL)

    def test_fari_composition(self):
        rng = np.random.default_rng(4)
        X = rng.normal(size=(3000, 6)); y = rng.integers(0, 4, 3000); X[:, 0] += y
        _, c = fari.fari_scores(X, y, scale="raw")
        manual = c["eta2_H"] * c["mean_abs_cliff"] * c["MI"] / np.log1p(c["VIF"])
        np.testing.assert_allclose(c["raw"], manual, atol=TOL)
        self.assertTrue(np.all(c["raw"] >= 0))


# ------------------------------------------------------------------ Layer B
def _fake_models(seed, quick):
    return {"RF": (RandomForestClassifier(n_estimators=30, n_jobs=1, random_state=seed), {"max_depth": [None, 6]}),
            "LR": (make_pipeline(StandardScaler(), LogisticRegression(max_iter=200)),
                   {"logisticregression__C": [0.1, 1.0]})}


def _signal_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    y = rng.choice(4, n, p=[.66, .15, .14, .05])
    ind = np.column_stack([rng.normal(size=n) + s * (y == c) for s, c in [(2, 1), (2, 2), (2, 3), (1.5, 1)]])
    base = np.column_stack([rng.normal(size=n) + s * (y == c) for s, c in [(2, 1), (2, 2), (2, 3), (1.5, 2)]])
    dup = base + 0.1 * rng.normal(size=base.shape)
    noise = rng.normal(size=(n, 8))
    X = np.hstack([ind, base, dup, noise])
    names = ([f"indep{i}" for i in range(4)] + [f"red{i}" for i in range(4)] +
             [f"dup{i}" for i in range(4)] + [f"noise{i}" for i in range(8)])
    return X, y, names


class B_Leakage(unittest.TestCase):
    def test_outer_test_fold_cannot_influence_selection(self):
        """Corrupt ONLY the outer test rows; every audit quantity, tau and feature count must be identical."""
        import run_nested_cv as rnc
        rnc.models = _fake_models
        X, y, names = _signal_data(900, 7)
        tr, te = next(StratifiedKFold(5, shuffle=True, random_state=0).split(X, y))
        Xc, yc = X.copy(), y.copy()
        rng = np.random.default_rng(99)
        Xc[te] = rng.normal(size=Xc[te].shape) * 50; yc[te] = rng.permutation(yc[te])
        args = types.SimpleNamespace(seed=1, max_audit=50000, fari_scale="rank", inner=3, quick=True, alpha=0.05)
        o1, s1, a1 = rnc.run_fold(0, tr, te, X, y, names, args)
        o2, s2, a2 = rnc.run_fold(0, tr, te, Xc, yc, names, args)
        pd.testing.assert_frame_equal(a1.reset_index(drop=True), a2.reset_index(drop=True))      # FARI, eta2_H, delta, MI, VIF
        d1, d2 = pd.DataFrame(o1), pd.DataFrame(o2)
        pd.testing.assert_frame_equal(d1[["model", "condition", "n_features", "tau"]],
                                      d2[["model", "condition", "n_features", "tau"]])         # tau, subset sizes
        self.assertEqual(s1, s2)                                                                # selected features
        # sanity: the test fold IS used for the final estimate (so the check above is not vacuous)
        self.assertGreater((d1.macro_f1 - d2.macro_f1).abs().max(), 0.05)

    def test_noise_negative_control(self):
        """Pure-noise data: leak-proof estimate ~ chance, leaky (audit on all rows) estimate is optimistic."""
        clean, leaky = [], []
        for seed in range(6):
            rng = np.random.default_rng(100 + seed)
            n, p = 240, 150
            X = rng.normal(size=(n, p)); y = np.repeat(np.arange(4), n // 4)
            for leak, store in [(False, clean), (True, leaky)]:
                f1s = []
                for tr, te in StratifiedKFold(4, shuffle=True, random_state=seed).split(X, y):
                    a_idx = np.arange(n) if leak else tr
                    s, _ = fari.fari_scores(X[a_idx], y[a_idx], seed, scale="rank")
                    cols = np.where(s >= 0.9)[0]                       # tau = 0.9 -> top ~10 % features
                    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=300)).fit(X[tr][:, cols], y[tr])
                    f1s.append(f1_score(y[te], m.predict(X[te][:, cols]), average="macro"))
                store.append(np.mean(f1s))
        clean, leaky = np.array(clean), np.array(leaky)
        print(f"\n   noise control (chance = 0.25): leak-proof {clean.mean():.3f}  leaky {leaky.mean():.3f}")
        t = stats.ttest_1samp(clean, 0.25)
        self.assertGreater(t.pvalue, 0.01)                              # leak-proof not distinguishable from chance
        self.assertGreater(leaky.mean(), clean.mean() + 0.03)           # leaky pipeline is optimistic


# ------------------------------------------------------------------ Layer C
class C_FariBehaviour(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.X, cls.y, cls.names = _signal_data(4000, 11)
        cls.score, cls.comp = fari.fari_scores(cls.X, cls.y, 0, scale="rank")
        cls.names = np.array(cls.names)

    def grp(self, prefix): return np.array([n.startswith(prefix) for n in self.names])

    def test_noise_scored_below_independent_signal(self):
        raw = self.comp["raw"]
        self.assertLess(raw[self.grp("noise")].max(), raw[self.grp("indep")].min())

    def test_redundancy_is_penalised(self):
        vif, raw = self.comp["VIF"], self.comp["raw"]
        red = self.grp("red") | self.grp("dup")
        self.assertGreater(vif[red].min(), 10 * vif[self.grp("indep")].max())
        self.assertGreater(raw[self.grp("indep")].mean(), raw[red].mean())

    def test_subset_keeps_macro_f1_with_fewer_features(self):
        TOL_F1 = 0.02          # test-harness tolerance on synthetic data, NOT a manuscript threshold
        keep = np.where(self.score >= 0.5)[0]          # tau = 0.5
        self.assertLess(len(keep), self.X.shape[1])
        d = []
        for tr, te in StratifiedKFold(5, shuffle=True, random_state=0).split(self.X, self.y):
            r = {}
            for nm, cols in [("full", np.arange(self.X.shape[1])), ("fari", keep)]:
                m = RandomForestClassifier(100, random_state=0, n_jobs=1).fit(self.X[tr][:, cols], self.y[tr])
                r[nm] = f1_score(self.y[te], m.predict(self.X[te][:, cols]), average="macro")
            d.append(r["fari"] - r["full"])
        print(f"\n   F1(FARI tau=0.5, {len(keep)} feats) - F1(Full, {self.X.shape[1]}): mean {np.mean(d):+.4f}")
        self.assertGreater(np.mean(d), -TOL_F1)


# ------------------------------------------------------------------ Layer D
class D_DatasetArithmetic(unittest.TestCase):
    def test_class_counts_and_percentages(self):
        counts = dict(benign=428103, defacement=96457, phishing=93920, malware=32520)
        pct = dict(benign=65.8, defacement=14.8, phishing=14.4, malware=5.0)
        self.assertEqual(sum(counts.values()), 651000)
        for k, v in counts.items():
            self.assertAlmostEqual(100 * v / 651000, pct[k], places=1)

    def test_stratified_folds_preserve_class_ratio(self):
        n = 6510; y = np.repeat([0, 1, 2, 3], [4281, 965, 939, 325]); X = np.zeros((n, 1))
        ratio = np.bincount(y) / n
        for _, te in StratifiedKFold(10, shuffle=True, random_state=0).split(X, y):
            np.testing.assert_allclose(np.bincount(y[te], minlength=4) / len(te), ratio, atol=0.005)


if __name__ == "__main__":
    unittest.main(verbosity=2)
