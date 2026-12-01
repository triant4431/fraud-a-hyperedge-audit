import sys
import unittest
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.hyperedges import multikey_neighbor_features, future_exposure, exposure_rate
from fraud_a.invariance import check_future_invariance


class TestHyperedges(unittest.TestCase):
    def test_oracle(self):
        rng = np.random.default_rng(17)
        df = pd.DataFrame({'t': rng.integers(0, 10, 60), 'a': rng.random(60),
                           'k': rng.choice([1, 2, None], 60), 'l': rng.choice(['a', 'b', None], 60)})
        for mode in ('pit', 'future'):
            got = multikey_neighbor_features(df, ['k', 'l'], 3, mode, time_col='t', amount_col='a')
            for i, row in df.iterrows():
                hits = []
                key_hits = set()
                for j, other in df.iterrows():
                    dt = other.t - row.t
                    if j == i or not (-3 <= dt < 0 if mode == 'pit' else abs(dt) <= 3):
                        continue
                    shared = [key for key in ('k', 'l') if pd.notna(row[key]) and row[key] == other[key]]
                    if shared:
                        hits.append((j, len(shared)))
                        key_hits.update(shared)
                expected = [len(hits), df.loc[[j for j, _ in hits], 'a'].mean(),
                            sum(n >= 2 for _, n in hits), len(key_hits)]
                np.testing.assert_allclose(got.iloc[i], expected, equal_nan=True)
        exp = future_exposure(df, ['k', 'l'], 3, time_col='t')
        for i, row in df.iterrows():
            count = sum(j != i and 0 <= other.t - row.t <= 3 and any(pd.notna(row[k]) and row[k] == other[k] for k in ('k', 'l')) for j, other in df.iterrows())
            self.assertEqual(exp.iloc[i], count)
        self.assertEqual(exposure_rate(exp), (exp > 0).mean())

    def test_invariance_and_cap(self):
        df = pd.DataFrame({'t': np.arange(12), 'a': np.arange(12.), 'k': ['x'] * 12})
        def build(d, mode):
            return multikey_neighbor_features(d, ['k'], 4, mode, time_col='t', amount_col='a')
        def perturb(d, cutoff):
            return d[d.t < cutoff]
        self.assertEqual(check_future_invariance(df, 6, 't', lambda d: build(d, 'pit'), perturb)[1], [])
        self.assertTrue(check_future_invariance(df, 6, 't', lambda d: build(d, 'future'), perturb)[1])
        capped = multikey_neighbor_features(df, ['k'], 4, 'future', time_col='t', amount_col='a', max_group_size=2)
        self.assertGreater(capped.attrs['cap_hit_fraction'], 0)
        self.assertTrue((capped.iloc[:, 0] <= 2).all())
        pd.testing.assert_frame_equal(build(df, 'pit'), multikey_neighbor_features(df, ['k'], 4, 'pit', time_col='t', amount_col='a', max_group_size=None))
