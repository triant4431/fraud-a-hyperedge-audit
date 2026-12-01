import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_a.evaluate import (average_precision, block_ids, decide_h_a1,
                              paired_block_bootstrap, rates_at_threshold, threshold_at_fpr)


class TestEvaluate(unittest.TestCase):
    def test_ap_ties_and_perfect(self):
        rng = np.random.default_rng(7)
        for _ in range(30):
            y = rng.integers(0, 2, 100)
            scores = rng.integers(0, 6, 100)
            expected = sum(((scores >= s) & (y == 1)).sum() / (scores >= s).sum()
                           for s in scores[y == 1]) / y.sum()
            self.assertAlmostEqual(average_precision(y, scores), expected)
        self.assertEqual(average_precision([1, 1, 0], [3, 2, 1]), 1)
        self.assertTrue(np.isnan(average_precision([0], [1])))
        with self.assertRaises(ValueError):
            average_precision([2], [1])

    def test_threshold_ties_and_minimal(self):
        y, scores = [0, 0, 0, 0, 1], [1., 2., 2., 3., 4.]
        for target in [0, .25, .5, .75]:
            thr = threshold_at_fpr(y, scores, target)
            self.assertLessEqual(rates_at_threshold(y, scores, thr)["fpr"], target)
            self.assertGreater(rates_at_threshold(y, scores, np.nextafter(thr, -np.inf))["fpr"], target)
        self.assertEqual(threshold_at_fpr(y, scores, 1), -np.inf)

    def test_paired_blocks_and_reproducibility(self):
        y = [1, 1, 1, 1]
        a, b = [1, 1, 1, 1], [0, 1, 1, 1]
        args = (y, a, b, .5, .5, [0, 0, 1, 1], 200, 4)
        result = paired_block_bootstrap(*args)
        self.assertEqual(result, paired_block_bootstrap(*args))
        self.assertEqual(result["diff"], .25)
        self.assertEqual(result["ci"], (0., .5))
        same = paired_block_bootstrap(y, a, a, .5, .5, [0, 0, 1, 1], 50, 9)
        self.assertEqual(same["ci"], (0., 0.))
        self.assertEqual(same["diff"], 0)
        np.testing.assert_array_equal(block_ids([-1, 0, 9, 10], 10), [-1, 0, 0, 1])
        skipped = paired_block_bootstrap([1, 0], [1, 0], [1, 0], .5, .5, [0, 1], 100, 2)
        self.assertGreater(skipped["n_skipped"], 0)

    def test_decisions(self):
        for low, high, label in [(.021, .1, "supported_ge_threshold"),
                                  (.02, .03, "leak_present_size_uncertain"),
                                  (.001, .005, "leak_present_size_uncertain"),
                                  (-.01, .01, "no_practical_difference"),
                                  (0, .02, "inconclusive")]:
            self.assertEqual(decide_h_a1(low, high), label)
