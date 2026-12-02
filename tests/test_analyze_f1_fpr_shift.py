import importlib.util
from pathlib import Path
import unittest
import numpy as np

spec = importlib.util.spec_from_file_location('analysis_shift', Path(__file__).resolve().parents[1] / 'scripts/analyze_f1_fpr_shift.py')
a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(a)

class AnalysisHelpersTest(unittest.TestCase):
    def test_quantile_match_keeps_cutoff_ties_out(self):
        scores = np.array([.9, .8, .8, .1])
        threshold, ties, allowed = a.matched_threshold(scores, 2, 4)
        self.assertEqual((ties, allowed), (2, 2))
        self.assertEqual(int((scores >= threshold).sum()), 1)
        self.assertGreater(threshold, .8)

    def test_daily_excess_sum(self):
        y = np.array([0, 0, 1, 0, 0]); scores = np.array([.9, .1, .8, .7, .2]); time = np.array([1,2,3,86401,86402])
        result = a.daily(y, scores, time, .5, .25)
        self.assertAlmostEqual(sum(x['excess_fp'] for x in result), 2 - .25 * 4)
        self.assertAlmostEqual(sum(x['excess_share'] for x in result), 1)

    def test_bootstrap_fixed_seed(self):
        y=np.array([0,1,0,1,0,1]); x=np.array([.9,.9,.1,.4,.8,.2]); z=np.array([.1,.9,.9,.8,.1,.1]); blocks=np.array([0,0,1,1,2,2])
        self.assertEqual(a.bootstrap(y,x,z,.5,.5,blocks,100,0), a.bootstrap(y,x,z,.5,.5,blocks,100,0))

    def test_ks_hand_case_with_ties(self):
        self.assertAlmostEqual(a.ks(np.array([1,2,2,3]),np.array([2,3,4,4])), .5)

if __name__ == '__main__': unittest.main()
