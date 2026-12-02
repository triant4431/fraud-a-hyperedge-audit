import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.keys import (add_composite_keys, validate_keys, complete_window_mask,
                          MAIN_KEYS, REPLICATION_KEYS)

class TestKeys(unittest.TestCase):
    def test_composite(self):
        df = pd.DataFrame({'card1': [1, 1.0, 'a|b', 'a', None, 2],
                           'addr1': [2, 2.0, 'c', 'b|c', 2, None]})
        original = df.copy(deep=True)
        out = add_composite_keys(df)
        pd.testing.assert_frame_equal(df, original)
        self.assertEqual(out.iloc[0, 2], out.iloc[1, 2])
        self.assertNotEqual(out.iloc[2, 2], out.iloc[3, 2])
        self.assertTrue(out.iloc[4:, 2].isna().all())
    def test_validation_and_window(self):
        validate_keys(MAIN_KEYS, 'main')
        validate_keys(REPLICATION_KEYS, 'replication')
        for keys, scheme in [(['R_emaildomain'], 'main'), (['unknown'], 'replication'), ([], 'other')]:
            with self.assertRaises(ValueError): validate_keys(keys, scheme)
        np.testing.assert_array_equal(complete_window_mask([0, 5, 6], 5, 10), [True, True, False])
