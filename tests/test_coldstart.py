import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from fraud_a.coldstart import cold_start_mask, warmup_mask, did_recall, did_block_bootstrap


class TestColdStart(unittest.TestCase):
    def test_masks(self):
        np.testing.assert_array_equal(cold_start_mask([0, 1, np.nan], 0), [True, False, False])
        np.testing.assert_array_equal(cold_start_mask(pd.Series([0, pd.NA], dtype="Int64"), 0), [True, False])
        np.testing.assert_array_equal(warmup_mask([9, 10, 11], 5, 5), [True, False, False])

    def test_did_and_bootstrap(self):
        y = [1, 1, 0, 1, 1, 0]
        base = [1, 0, 1, 1, 0, 0]
        aug = [1, 1, 0, 1, 0, 1]
        group = ["cold"] * 3 + ["warm"] * 3
        result = did_recall(y, base, aug, .5, .5, group)
        self.assertEqual(result["did"], .5)
        self.assertEqual(result["cold"]["fpr_base"], 1)
        self.assertEqual(result["warm"]["fpr_aug"], 1)
        args = (y, base, aug, .5, .5, group, [0, 0, 0, 1, 1, 1], 100, 3)
        boot = did_block_bootstrap(*args)
        self.assertEqual(boot, did_block_bootstrap(*args))
        self.assertEqual(boot["ci"], (.5, .5))
        self.assertGreater(boot["n_skipped"], 0)
        self.assertEqual(did_recall([1, 1], [1, 1], [1, 1], .5, .5, [True, False])["did"], 0)
