import sys
import unittest
from pathlib import Path
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.split import scheme_boundaries, assign_split
from fraud_a.config import load_config

class TestSplit(unittest.TestCase):
    def test_schemes(self):
        times = pd.Series(range(100))
        for scheme, expected in [('main', [60,20,20]), ('replication', [70,15,15])]:
            groups = assign_split(times, *scheme_boundaries(times, scheme))
            self.assertEqual([int((groups == name).sum()) for name in ('train','valid','test')], expected)
        tied = pd.Series([0,1,2,3,3,3,4,5,6,7])
        groups = assign_split(tied, *scheme_boundaries(tied, 'main'))
        self.assertTrue((groups.groupby(tied).nunique() == 1).all())
        with self.assertRaises(ValueError): scheme_boundaries(times, 'bad')
    def test_config(self):
        cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/experiment.toml')
        self.assertEqual((cfg['split']['replication']['train_frac'], cfg['split']['replication']['valid_frac']), (.7,.15))
