import sys
import unittest
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
from run_es_split import validation_partition, eligibility, calibrated, reproduce
from fraud_a import evaluate


class SplitDriverTests(unittest.TestCase):
    def test_cutoff_ties_and_partition(self):
        times = np.array([3, 1, 2, 2, 4, 2])
        cutoff, early, late = validation_partition(times)
        self.assertEqual(cutoff, 2)
        np.testing.assert_array_equal(early, [False, True, False, False, False, False])
        self.assertTrue(np.all(early ^ late))
        self.assertLess(times[early].max(), times[late].min())
        self.assertEqual(validation_partition([1, 2, 3, 4, 5])[0], 3)

    def test_eligibility(self):
        early = np.array([True]*3 + [False]*100)
        late = ~early
        y = np.array([0, 1, 0] + [0]*99 + [1])
        e = eligibility(y, early, late)
        self.assertEqual(e['unavailable'], {'A': True, 'B': True})
        y = np.array([0, 0, 0] + [0]*100)
        e = eligibility(y, early, late)
        self.assertEqual(e['unavailable'], {'A': True, 'B': False})

    def test_b_and_r_reproduction(self):
        yv = np.array([0, 1]*150); sv = np.linspace(0, 1, 300)
        yt = np.array([0, 1]*20); st = np.linspace(0, 1, 40)
        late = np.arange(300) >= 50
        b = calibrated(yv, sv, yt, st, late)
        self.assertEqual(b['threshold'], evaluate.threshold_at_fpr(yv[late], sv[late], .01))
        threshold = evaluate.threshold_at_fpr(yv, sv, .01)
        stored = {'threshold_valid_fpr': threshold, 'test_all': evaluate.rates_at_threshold(yt, st, threshold), 'classification': {'all': {'valid_fpr': evaluate.classification_at_threshold(yt, st, threshold)}}}
        self.assertEqual(reproduce(yv, sv, yt, st, late, stored)['reproduction']['status'], 'PASS')
        altered = st.copy(); altered[0] = 1
        self.assertEqual(reproduce(yv, sv, yt, altered, late, stored)['reproduction']['status'], 'FAIL')

if __name__ == '__main__': unittest.main()
