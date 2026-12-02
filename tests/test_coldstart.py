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

    def test_eval_groups_full_history_and_warmup(self):
        from fraud_a.coldstart import cold_start_eval_groups
        df = pd.DataFrame({'card1': [1, 1, 1, 1, 2], 'addr1': [2, 2, 2, 2, np.nan], 't': [0, 10, 10, 20, 20]})
        groups, counts = cold_start_eval_groups(df, 'card1+addr1', 't', 2, 10)
        self.assertEqual(list(groups), [None, 'cold', 'cold', 'warm', None])
        self.assertEqual(counts, {'cold': 2, 'warm': 1, 'missing_combo': 1, 'excluded_warmup': 1})
        selected, _ = cold_start_eval_groups(df, 'card1+addr1', 't', 0, 10, rows=[1, 3])
        self.assertEqual(list(selected), ['warm', 'warm'])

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

    def test_groups_and_no_d1(self):
        import inspect
        import fraud_a.coldstart as module
        from fraud_a.pit_features import prior_count
        df = pd.DataFrame({'card1':[1,1,1,1,1], 'addr1':[2,2,2,2,np.nan], 't':[0,1,1,2,3]})
        counts = prior_count(df, 'card1+addr1', time_col='t')
        np.testing.assert_allclose(counts, [0,1,1,3,np.nan], equal_nan=True)
        groups = module.cold_start_groups(counts, 2)
        self.assertEqual(list(groups), ['cold','cold','cold','warm',None])
        self.assertEqual(module.count_missing_combo(groups), 1)
        self.assertNotEqual(list(module.cold_start_groups(counts, 0)), list(groups))
        self.assertNotIn('D1', inspect.getsource(module))
