import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.hyperedges import (multikey_neighbor_features, _features_reference,
                                replication_neighbor_features, _replication_reference)


class Equivalence(unittest.TestCase):
    def compare(self, a, b):
        self.assertEqual(a.attrs, b.attrs)
        self.assertTrue(a.index.equals(b.index))
        self.assertEqual(list(a.dtypes), list(b.dtypes))
        self.assertEqual(list(a.columns), list(b.columns))
        for col in a:
            if col.endswith('_amt_mean'):
                # Prefix differences may round differently from direct means.
                np.testing.assert_allclose(a[col], b[col], rtol=1e-9, atol=1e-12, equal_nan=True)
            else:
                np.testing.assert_array_equal(a[col], b[col])

    def test_random(self):
        rng = np.random.default_rng(531)
        for _ in range(12):
            n = 35
            df = pd.DataFrame({'t': rng.integers(0, 8, n), 'id': rng.integers(0, 8, n),
                               'a': rng.choice([np.nan, 0., 1., 33.25], n),
                               **{f'k{x}': rng.choice([None, 'a', 'b', 'c'], n) for x in range(4)}},
                              index=rng.integers(0, 10, n))
            for k in range(1, 5):
                keys = [f'k{x}' for x in range(k)]
                for mode in ('pit', 'fo', 'pf', 'future'):
                    for window in (0, 1, 4, 10):
                        args = (df, keys, window, mode)
                        self.compare(multikey_neighbor_features(*args, time_col='t', amount_col='a'),
                                     _features_reference(*args, time_col='t', amount_col='a'))
            for mode in ('pit', 'pf'):
                for window in (0, 2, 10):
                    for cap, total in ((1, 1), (2, 3), (3, 2), (10, 50)):
                        kw = dict(time_col='t', id_col='id', amount_col='a', per_relation_cap=cap, total_cap=total)
                        args = (df, ['k0', 'k1', 'k2'], window, mode)
                        self.compare(replication_neighbor_features(*args, **kw), _replication_reference(*args, **kw))

    def test_dense(self):
        df = pd.DataFrame({'t': np.arange(3000), 'a': np.arange(3000.) / 7, 'k': 'x'})
        args = (df, ['k'], 86400, 'pf')
        self.compare(multikey_neighbor_features(*args, time_col='t', amount_col='a'),
                     _features_reference(*args, time_col='t', amount_col='a'))
