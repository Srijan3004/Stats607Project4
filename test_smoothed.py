import unittest

import numpy as np

from rlcp_regression import SmoothedRLCP


class TestSmoothedRLCP(unittest.TestCase):
    def test_tied_cutoff_can_be_open_or_closed(self):
        for kernel in ("box", "gaussian"):
            model = SmoothedRLCP([0, 0, 0], [1, 1, 2], bandwidth=1, kernel=kernel)
            cutoffs, closed = model.thresholds(
                [0, 0], alpha=0.4, centers=[0, 0], uniforms=[0.1, 0.3])
            np.testing.assert_array_equal(cutoffs, [1, 1])
            np.testing.assert_array_equal(closed, [False, True])

    def test_empty_and_infinite_cutoffs(self):
        model = SmoothedRLCP([0], [1], bandwidth=1, kernel="box")
        cutoffs, closed = model.thresholds(
            [5, 5], centers=[5, 5], uniforms=[0.01, 0.9])
        np.testing.assert_array_equal(cutoffs, [-np.inf, np.inf])
        np.testing.assert_array_equal(closed, [False, False])
