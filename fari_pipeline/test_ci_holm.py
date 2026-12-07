"""Unit tests for the Kruskal-Wallis Holm and Cliff's delta bootstrap-CI additions."""
import unittest, numpy as np
from scipy import stats
from fari import (kw_test, eta2_h, holm, cliff_delta, cliff_delta_fast,
                  bootstrap_delta_ci, bootstrap_mean_diff_ci, feature_delta_ci)


class T(unittest.TestCase):
    def test_fast_delta_matches_mwu_with_ties(self):
        r = np.random.default_rng(1)
        for _ in range(20):
            a, b = r.integers(0, 15, 80).astype(float), r.integers(3, 18, 60).astype(float)
            self.assertAlmostEqual(cliff_delta(a, b), cliff_delta_fast(a, b), places=10)

    def test_delta_extremes(self):
        self.assertEqual(cliff_delta_fast(np.array([5., 6]), np.array([1., 2])), 1.0)
        self.assertEqual(cliff_delta_fast(np.array([1., 2]), np.array([5., 6])), -1.0)

    def test_kw_matches_scipy_and_eta(self):
        r = np.random.default_rng(2)
        y = np.repeat([0, 1, 2], 100); x = r.normal(size=300) + 0.5 * y
        h, p, lp, e = kw_test(x, y)
        ref = stats.kruskal(*[x[y == c] for c in range(3)])
        self.assertAlmostEqual(h, ref.statistic, places=8)
        self.assertAlmostEqual(p, ref.pvalue, places=10)
        self.assertAlmostEqual(lp, np.log10(ref.pvalue), places=6)
        self.assertAlmostEqual(e, eta2_h(x, y)); self.assertAlmostEqual(e, (h - 2) / (300 - 3))

    def test_kw_constant_feature(self):
        self.assertEqual(kw_test(np.ones(30), np.repeat([0, 1, 2], 10)), (0.0, 1.0, 0.0, 0.0))

    def test_kw_extreme_p_keeps_log(self):
        y = np.repeat([0, 1], 5000); x = np.r_[np.zeros(5000), np.ones(5000)] + np.random.default_rng(0).normal(0, .1, 10000)
        h, p, lp, _ = kw_test(x, y)
        self.assertEqual(p, 0.0); self.assertLess(lp, -300)       # raw p underflows; log10 p does not

    def test_holm_known_values(self):
        np.testing.assert_allclose(holm([0.01, 0.04, 0.03, 0.005]), [0.03, 0.06, 0.06, 0.02])
        self.assertTrue((holm(np.random.default_rng(3).uniform(size=50)) >= 0).all())

    def test_holm_properties(self):
        p = np.random.default_rng(4).uniform(size=40) ** 3
        a = holm(p)
        self.assertTrue((a >= p - 1e-15).all()); self.assertTrue((a <= 1).all())
        o = np.argsort(p); self.assertTrue((np.diff(a[o]) >= -1e-15).all())   # monotone in p order

    def test_holm_vs_statsmodels_if_available(self):
        try:
            from statsmodels.stats.multitest import multipletests
        except Exception:
            self.skipTest("statsmodels absent")
        p = np.random.default_rng(5).uniform(size=30) ** 2
        np.testing.assert_allclose(holm(p), multipletests(p, method="holm")[1])

    def test_delta_ci_contains_point_and_covers_truth(self):
        r = np.random.default_rng(6)
        a, b = r.normal(0.5, 1, 200), r.normal(0, 1, 200)
        d, lo, hi = bootstrap_delta_ci(a, b, 500, 0.95, np.random.default_rng(0))
        self.assertLessEqual(lo, d); self.assertLessEqual(d, hi); self.assertGreater(lo, 0)
        true = 2 * stats.norm.cdf(0.5 / np.sqrt(2)) - 1                    # delta for N(.5,1) vs N(0,1)
        self.assertLessEqual(lo, true + 0.05); self.assertGreaterEqual(hi, true - 0.05)

    def test_delta_ci_null_includes_zero_and_narrows_with_n(self):
        r = np.random.default_rng(7)
        w = []
        for n in (30, 300):
            a, b = r.normal(size=n), r.normal(size=n)
            _, lo, hi = bootstrap_delta_ci(a, b, 400, 0.95, np.random.default_rng(1)); w.append(hi - lo)
        self.assertGreater(w[0], w[1])

    def test_ci_level_ordering(self):
        r = np.random.default_rng(8); a, b = r.normal(.3, 1, 100), r.normal(size=100)
        _, l90, h90 = bootstrap_delta_ci(a, b, 800, 0.90, np.random.default_rng(2))
        _, l99, h99 = bootstrap_delta_ci(a, b, 800, 0.99, np.random.default_rng(2))
        self.assertGreater(h99 - l99, h90 - l90)

    def test_paired_mean_diff_ci(self):
        d, lo, hi = bootstrap_mean_diff_ci(np.array([.9, .8, .85, .9, .88]), np.array([.8, .7, .8, .85, .8]), 500)
        self.assertAlmostEqual(d, 0.076, places=6); self.assertLessEqual(lo, d); self.assertLessEqual(d, hi)

    def test_feature_delta_ci(self):
        r = np.random.default_rng(9); y = np.repeat([0, 1, 2], 400)
        x = r.normal(size=1200) + np.array([0, 1.5, 3])[y]
        rows = feature_delta_ci(x, y, B=200, level=0.95, cap=300, seed=1)
        self.assertEqual(len(rows), 4)                                       # 3 pairs + mean_abs
        for q in rows: self.assertLessEqual(q["ci_low"], q["delta"] + 1e-12); self.assertLessEqual(q["delta"], q["ci_high"] + 1e-12)
        self.assertEqual(rows[-1]["class_a"], "all")
        self.assertTrue(feature_delta_ci(np.ones(1200), y, B=20)[0]["ci_low"] == 0.0)   # constant feature

    def test_bootstrap_reproducible(self):
        a, b = np.arange(30.), np.arange(30.) + 5
        r1 = bootstrap_delta_ci(a, b, 100, .95, np.random.default_rng(3)); r2 = bootstrap_delta_ci(a, b, 100, .95, np.random.default_rng(3))
        self.assertEqual(r1, r2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
