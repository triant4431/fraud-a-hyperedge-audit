import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_a.evaluate import (MAIN_PAIR, SECONDARY_PAIRS, average_precision, block_ids,
                              bonferroni_alpha, decide_h_a1, leak_contrast_bootstrap,
                              pair_alpha, paired_block_bootstrap, rates_at_threshold, threshold_at_fpr)


class TestEvaluate(unittest.TestCase):
    def test_unavailable_decision(self):
        from fraud_a.evaluate import decide_h_a1_or_unavailable
        self.assertEqual(decide_h_a1_or_unavailable(float('nan'), 1), ('inconclusive', True))
        self.assertEqual(decide_h_a1_or_unavailable(1, 0), ('inconclusive', True))
        self.assertEqual(decide_h_a1_or_unavailable(.03, .04), ('supported_ge_threshold', False))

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
        cases = [(.021, .1, "supported_ge_threshold"),
                 (.02, .03, "leak_present_size_uncertain"),
                 (.001, .005, "no_practical_difference"),
                 (-.01, .01, "no_practical_difference"),
                 (0, .02, "inconclusive"),
                 (.0101, .0102, "leak_present_size_uncertain"),
                 (.005, .0099, "no_practical_difference"),
                 (.025, .03, "supported_ge_threshold"),
                 (-.03, -.02, "inconclusive")]
        for low, high, label in cases:
            with self.subTest(low=low, high=high):
                self.assertEqual(decide_h_a1(low, high), label)
        for low, high in [(np.nan, 0), (0, np.nan), (.1, .01)]:
            with self.assertRaises(ValueError):
                decide_h_a1(low, high)

    def test_pair_alpha(self):
        self.assertEqual(bonferroni_alpha(.05, 4), .0125)
        self.assertEqual(pair_alpha(*MAIN_PAIR), .05)
        for pair in SECONDARY_PAIRS:
            self.assertEqual(pair_alpha(*pair), .0125)
            with self.assertRaises(ValueError):
                pair_alpha(*reversed(pair))
        for pair in [("DeviceInfo", "card1"), ("addr1", "P_emaildomain")]:
            with self.assertRaises(ValueError):
                pair_alpha(*pair)
        for alpha, m in [(0, 4), (1, 4), (np.nan, 4), (.05, 0), (.05, 1.5), (.05, True)]:
            with self.assertRaises(ValueError):
                bonferroni_alpha(alpha, m)

    def test_leak_contrast_bootstrap(self):
        y = [1, 1, 1, 1, 0, 0]
        pf_a = [1, 1, 1, 0, 0, 0]
        po_a = [1, 0, 0, 0, 0, 0]
        pf_b = [1, 1, 0, 0, 0, 0]
        po_b = [1, 0, 0, 0, 0, 0]
        args = (y, pf_a, po_a, pf_b, po_b, .5, .5, .5, .5,
                [0, 1, 2, 3, 4, 5], 2000, 42)
        result = leak_contrast_bootstrap(*args)
        self.assertEqual(result, leak_contrast_bootstrap(*args))
        self.assertEqual(result["diff"], .25)
        self.assertEqual([result[k] for k in ("recall_pf_a", "recall_po_a", "recall_pf_b", "recall_po_b")],
                         [.75, .25, .5, .25])
        self.assertGreater(result["n_skipped"], 0)
        varied = ([1] * 20, [1] * 10 + [0] * 10, [0] * 20,
                  [1] * 5 + [0] * 15, [0] * 20,
                  .5, .5, .5, .5, list(range(20)), 2000, 42)
        ordinary = leak_contrast_bootstrap(*varied)
        corrected = leak_contrast_bootstrap(*varied, alpha=.0125)
        self.assertLess(corrected["ci"][0], ordinary["ci"][0])
        self.assertGreater(corrected["ci"][1], ordinary["ci"][1])
        self.assertEqual(corrected["alpha"], .0125)
        same = leak_contrast_bootstrap(y, pf_a, po_a, pf_a, po_a,
                                       .5, .5, .5, .5, [0, 1, 2, 3, 4, 5], 100, 2)
        self.assertEqual((same["diff"], same["ci"]), (0., (0., 0.)))
        for bad_args in [(y, pf_a[:-1], po_a, pf_b, po_b, .5, .5, .5, .5, [0]*6, 10, 1),
                         (y, [np.nan]*6, po_a, pf_b, po_b, .5, .5, .5, .5, [0]*6, 10, 1),
                         (y, pf_a, po_a, pf_b, po_b, np.nan, .5, .5, .5, [0]*6, 10, 1),
                         (y, pf_a, po_a, pf_b, po_b, .5, .5, .5, .5, [0, 1, 2, 3, 4, np.nan], 10, 1)]:
            with self.assertRaises(ValueError):
                leak_contrast_bootstrap(*bad_args)

class TestF1Selection(unittest.TestCase):
    def test_ties_and_equal_max(self):
        from fraud_a.evaluate import threshold_at_f1, classification_at_threshold
        self.assertEqual(threshold_at_f1([1, 0, 1], [.9, .8, .8]), .8)
        self.assertEqual(threshold_at_f1([1, 0, 0, 1], [.9, .8, .7, .6]), .9)
        self.assertEqual(threshold_at_f1([0, 1, 1], [.5, .5, .5]), .5)
        self.assertEqual(threshold_at_f1([0, 0], [.2, .8]), float('inf'))
        r = classification_at_threshold([1, 0, 1, 0], [.9, .8, .4, .3], .5)
        self.assertEqual((r['tp'], r['fp'], r['fn'], r['tn'], r['n_flagged']), (1, 1, 1, 1, 2))
        self.assertEqual((r['precision'], r['recall'], r['fpr'], r['f1'], r['prevalence']), (.5, .5, .5, .5, .5))
        r = classification_at_threshold([1, 0], [.9, .1], float('inf'))
        self.assertEqual(r['f1'], 0); self.assertTrue(np.isnan(r['precision']))
        from fraud_a.evaluate import threshold_at_fpr
        valid_y, valid_score = [1, 0, 1, 0], [.9, .7, .6, .1]
        selected = (threshold_at_f1(valid_y, valid_score), threshold_at_fpr(valid_y, valid_score, .5))
        classification_at_threshold([1, 0], [.1, .9], selected[0])
        classification_at_threshold([0, 1], [.8, .2], selected[0])
        self.assertEqual(selected, (threshold_at_f1(valid_y, valid_score), threshold_at_fpr(valid_y, valid_score, .5)))
        for y, score in [([], []), ([2], [.1]), ([1], [float('nan')])]:
            with self.assertRaises(ValueError): threshold_at_f1(y, score)
