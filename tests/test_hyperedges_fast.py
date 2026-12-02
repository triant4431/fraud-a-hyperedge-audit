import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
from fractions import Fraction
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.hyperedges import (multikey_neighbor_features, _features_reference,
                                replication_neighbor_features, _replication_reference, future_exposure)
import fraud_a.hyperedges as hyperedges


class Equivalence(unittest.TestCase):
    def test_exact_risky_windows(self):
        cases = [([1e16, 1., -1e16, 0.], 'pit', 4, 3, 1/3),
                 ([1e308, 1e308, 0.], 'pit', 2, 2, 1e308),
                 ([1e308, 1e308, 0., -np.inf], 'pf', 4, 2, -np.inf)]
        for vals, mode, window, row, expected in cases:
            df = pd.DataFrame({'t': range(len(vals)), 'a': vals, 'k': 'x'})
            self.assertEqual(multikey_neighbor_features(df, ['k'], window, mode, time_col='t', amount_col='a').iloc[row, 1], expected)

    def test_exact_fuzz_and_fast_path(self):
        rng = np.random.default_rng(73)
        choices = [np.nan, np.inf, -np.inf, 1e308, -1e308, 1e16, -1e16, 1., 0.]
        for _ in range(25):
            df = pd.DataFrame({'t': rng.integers(0, 8, 20), 'a': rng.choice(choices, 20), 'k': rng.choice(['x', 'y', None], 20)})
            for mode in ('pit', 'fo', 'pf', 'future'):
                for window in (0, 1, 8):
                    got = multikey_neighbor_features(df, ['k'], window, mode, time_col='t', amount_col='a').iloc[:, 1].to_numpy()
                    for i, row in df.iterrows():
                        delta = df.t - row.t
                        mask = (df.k == row.k) & (delta != 0) & (abs(delta) <= window)
                        if mode == 'pit': mask &= delta < 0
                        if mode == 'fo': mask &= delta > 0
                        vals = df.loc[mask, 'a'].dropna().to_numpy()
                        if not len(vals) or (np.isposinf(vals).any() and np.isneginf(vals).any()): expected = np.nan
                        elif np.isposinf(vals).any(): expected = np.inf
                        elif np.isneginf(vals).any(): expected = -np.inf
                        else: expected = float(sum((Fraction.from_float(float(x)) for x in vals), Fraction()) / len(vals))
                        if np.isnan(expected): self.assertTrue(np.isnan(got[i]))
                        else: self.assertEqual(got[i], expected)
        df = pd.DataFrame({'t': np.arange(6000), 'a': rng.uniform(0, 1e6, 6000), 'k': 'x'})
        multikey_neighbor_features(df, ['k'], 6000, 'pf', time_col='t', amount_col='a')
        self.assertEqual(hyperedges.RISKY_WINDOW_FALLBACKS, 0)

    def test_future_exposure_keys(self):
        df = pd.DataFrame({'t': [0, 1], 'k': ['x', 'x']})
        for keys in (['k'], ('k',), pd.Index(['k']), np.array(['k'])):
            self.assertEqual(future_exposure(df, keys, 1, time_col='t').tolist(), [1, 0])
        for keys in ([], ['k', 'k']):
            with self.assertRaises(ValueError): future_exposure(df, keys, 1, time_col='t')
    def test_extreme_single_windows(self):
        for amounts in ([1., 1e24, 3.], [1e24, 1., 3.],
                        [np.inf, 1., 3.], [np.nan, 1., 3.],
                        [1e24, -1e24, 3., np.nan, 7.]):
            df = pd.DataFrame({'t': range(len(amounts)), 'a': amounts, 'k': 'x'})
            for mode in ('pit', 'fo', 'pf'):
                with np.errstate(invalid='ignore'):
                    actual = multikey_neighbor_features(df, ['k'], 1, mode, time_col='t', amount_col='a')
                    expected = _features_reference(df, ['k'], 1, mode, time_col='t', amount_col='a')
                self.compare(actual, expected)
        for amounts, row in (([1., 1e24, 3.], 1), ([1e24, 1., 3.], 2), ([np.inf, 1., 3.], 2)):
            df = pd.DataFrame({'t': range(3), 'a': amounts, 'k': 'x'})
            self.assertEqual(multikey_neighbor_features(df, ['k'], 1, 'pit', time_col='t', amount_col='a').iloc[row, 1], 1.)

    def test_key_collections(self):
        df = pd.DataFrame({'t': [0, 1], 'a': [1., 2.], 'id': [0, 1], 'k1': ['a', 'a'], 'k2': ['b', 'b']})
        for function, kw in ((multikey_neighbor_features, {}), (replication_neighbor_features, {'id_col': 'id'})):
            def run(keys):
                return function(df, keys, 2, 'pf', time_col='t', amount_col='a', **kw)
            expected = run(['k1', 'k2'])
            for collection in (('k1', 'k2'), pd.Index(['k1', 'k2']), np.array(['k1', 'k2'])):
                self.compare(run(collection), expected)
            for collection in ([], ['k1', 'k1']):
                with self.assertRaises(ValueError): run(collection)

    def test_random_extreme_amounts(self):
        rng = np.random.default_rng(981)
        for _ in range(20):
            amounts = rng.choice([np.nan, np.inf, -np.inf, 1e24, -1e24, 1., 3.], 35)
            df = pd.DataFrame({'t': np.arange(len(amounts)), 'a': amounts, 'k': 'x'})
            with np.errstate(invalid='ignore'):
                self.compare(multikey_neighbor_features(df, ['k'], 1, 'pit', time_col='t', amount_col='a'),
                             _features_reference(df, ['k'], 1, 'pit', time_col='t', amount_col='a'))
        # Opposing infinities in the same window follow the reference's NaN mean.
        df = pd.DataFrame({'t': [0, 1, 2], 'a': [np.inf, 0., -np.inf], 'k': 'x'})
        with np.errstate(invalid='ignore'):
            self.assertTrue(np.isnan(multikey_neighbor_features(df, ['k'], 2, 'pf', time_col='t', amount_col='a').iloc[1, 1]))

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
