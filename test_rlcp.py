import unittest
import numpy as np
from rlcp_regression import GaussianRLCP

class TestRLCP(unittest.TestCase):
    def test_reference(self):
        rng = np.random.default_rng(10)
        x = rng.normal(size=(50, 2))
        y = rng.normal(size=50)
        points = rng.normal(size=(8, 2))
        result = GaussianRLCP(x, y, np.zeros(50), bandwidth=1)
        intervals = result.predict_interval(points, np.ones(8), seed=21)
        centers = points + np.random.default_rng(21).normal(size=points.shape)
        for bounds, point, center in zip(intervals, points, centers):
            weights = np.exp(-0.5 * np.sum((np.vstack([x, point]) - center)**2, axis=1))
            pairs = sorted(zip(np.r_[abs(y), np.inf], weights))
            total = 0
            for radius, weight in pairs:
                total += weight
                if total >= 0.9 * sum(weights):
                    break
            np.testing.assert_allclose(bounds, [1-radius, 1+radius])

    def test_remote_point(self):
        fit = GaussianRLCP([0, 1], [1, 2], [0, 0], bandwidth=0.01)
        np.testing.assert_equal(fit.predict_interval([100], [2], seed=1), [[-np.inf, np.inf]])

    def test_invalid_alpha(self):
        fit = GaussianRLCP([0], [0], [0], bandwidth=1)
        with self.assertRaises(ValueError):
            fit.predict_interval([0], [0], alpha=1)
