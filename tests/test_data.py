import tempfile
import unittest
from pathlib import Path
import pandas as pd
from fraud_a.data import load_ieee

class TestData(unittest.TestCase):
    def test_prefix_identity_and_override(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            pd.DataFrame({'TransactionID':[3, 1, 2], 'TransactionDT':[20, 10, 10], 'TransactionAmt':[1, 2, 3], 'isFraud':[0, 1, 0], 'card1':[1, 2, 3], 'addr1':[1, None, 3], 'P_emaildomain':['a', 'b', None], 'R_emaildomain':['x', None, 'y']}).to_csv(root/'train_transaction.csv', index=False)
            pd.DataFrame({'TransactionID':[1], 'DeviceInfo':['phone']}).to_csv(root/'train_identity.csv', index=False)
            df, end = load_ieee(root, 2)
            self.assertEqual(df.TransactionID.tolist(), [1, 2])
            self.assertEqual(end, 10)
            self.assertTrue(pd.isna(df.DeviceInfo.iloc[1]))
            self.assertEqual(load_ieee(root, 2, file_end=20)[1], 20)
            self.assertEqual(load_ieee(root)[1], 20)
            for name in ('test_transaction.csv', 'test_identity.csv'):
                with self.assertRaises(ValueError): load_ieee(root/name)
