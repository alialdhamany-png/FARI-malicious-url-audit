"""Unit tests for noninf.py (bootstrap non-inferiority and Holm adjustment). Run: python test_noninferiority.py"""
import unittest
import numpy as np
from noninf import bootstrap_noninferiority, holm_adjust


def run(d, margin=0.01, seed=1, B=5000):
    return bootstrap_noninferiority(d, margin, 0.05, B, np.random.default_rng(seed))


class TestNonInf(unittest.TestCase):
    def test_small_positive_differences_pass(self):
        r = run([0.004, 0.006, 0.005, 0.003, 0.007, 0.005, 0.004, 0.006, 0.005, 0.005])
        self.assertGreater(r["lower"], -0.01); self.assertLess(r["p"], 0.05)

    def test_clear_deficit_fails(self):
        r = run([-0.02, -0.018, -0.022, -0.02, -0.019, -0.021, -0.02, -0.02, -0.018, -0.022])
        self.assertLess(r["lower"], -0.01); self.assertGreater(r["p"], 0.5)

    def test_noisy_small_deficit_fails(self):
        d = np.array([-0.04, 0.03, -0.03, 0.02, -0.02, 0.01, -0.04, 0.03, -0.03, 0.025]) - 0.0015
        d = d - d.mean() - 0.005                      # mean -0.005, sd about 0.03
        r = run(d); self.assertLess(r["lower"], -0.01); self.assertGreater(r["p"], 0.05)

    def test_p_and_bound_agree(self):
        rng = np.random.default_rng(3)
        for _ in range(20):
            d = rng.normal(rng.uniform(-0.02, 0.02), 0.01, 10)
            r = run(d, seed=5, B=4000)
            if abs(r["lower"] + 0.01) > 2e-3:         # skip bound-on-the-margin ties
                self.assertEqual(r["lower"] > -0.01, r["p"] < 0.05)

    def test_reproducible(self):
        d = np.linspace(-0.01, 0.02, 10)
        self.assertEqual(run(d, seed=7), run(d, seed=7))

    def test_bad_inputs(self):
        with self.assertRaises(ValueError): run([0.01] * 10, margin=0)
        with self.assertRaises(ValueError): run([0.01] * 10, margin=-0.01)
        with self.assertRaises(ValueError): run([0.01])

    def test_holm_matches_statsmodels(self):
        from statsmodels.stats.multitest import multipletests
        p = np.array([0.001, 0.04, 0.03, 0.2, 0.0004, 0.5, 0.012, 0.049])
        np.testing.assert_allclose(holm_adjust(p), multipletests(p, method="holm")[1])

    def test_holm_properties(self):
        a = holm_adjust([0.5, 0.9, 0.99]); self.assertTrue((a <= 1).all())
        self.assertAlmostEqual(holm_adjust([0.01])[0], 0.01)


if __name__ == "__main__":
    unittest.main(verbosity=2)
