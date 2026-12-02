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
        for mode in ('pit', 'fo', 'pf', 'future'):
            got = multikey_neighbor_features(df, ['k', 'l'], 3, mode, time_col='t', amount_col='a')
            for i, row in df.iterrows():
                hits = []
                key_hits = set()
                for j, other in df.iterrows():
                    dt = other.t - row.t
                    if j == i or not (-3 <= dt < 0 if mode == 'pit' else 0 < dt <= 3 if mode == 'fo' else 0 < abs(dt) <= 3):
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
            count = sum(j != i and 0 < other.t - row.t <= 3 and any(pd.notna(row[k]) and row[k] == other[k] for k in ('k', 'l')) for j, other in df.iterrows())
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

class TestWindowProperties(unittest.TestCase):
    def test_sets_and_boundaries(self):
        from fraud_a.hyperedges import _neighbors
        rng = np.random.default_rng(21)
        for _ in range(15):
            df = pd.DataFrame({'t': rng.integers(0, 8, 20), 'k': rng.choice([1, 2, None], 20)})
            sets = {m: [set(x) for x in _neighbors(df, ['k'], 3, m, 't')[0]] for m in ('pit','fo','pf')}
            for i in range(len(df)):
                self.assertEqual(sets['pf'][i], sets['pit'][i] | sets['fo'][i])
                for j in range(len(df)):
                    expected = pd.notna(df.k[i]) and df.k[i] == df.k[j] and -3 <= df.t[j]-df.t[i] < 0
                    self.assertEqual(j in sets['pit'][i], expected)
                    self.assertEqual(j in sets['fo'][i], i in sets['pit'][j])
        df = pd.DataFrame({'t':[0,3,3,6], 'k':['a']*4})
        self.assertEqual(set(_neighbors(df,['k'],3,'pf','t')[0][1]), {0,3})

    def test_replication_oracle(self):
        from fraud_a.hyperedges import replication_neighbor_features
        rng = np.random.default_rng(9)
        df = pd.DataFrame({'t':rng.integers(0,7,30), 'id':rng.permutation(30),
                           'a':rng.random(30), 'x':rng.choice([1,2,None],30),
                           'y':rng.choice(['a','b',None],30)})
        for mode in ('pit','pf'):
            out = replication_neighbor_features(df,['x','y'],3,mode,time_col='t',id_col='id',amount_col='a',per_relation_cap=2,total_cap=3)
            for i, row in df.iterrows():
                selected = {}
                for key in ('x','y'):
                    candidates = [j for j, r in df.iterrows() if pd.notna(row[key]) and row[key] == r[key] and
                                  (-3 <= r.t-row.t < 0 if mode == 'pit' else 0 < abs(r.t-row.t) <= 3)]
                    candidates.sort(key=lambda j:(abs(df.t[j]-row.t),df.id[j]))
                    for j in candidates[:2]: selected.setdefault(j,set()).add(key)
                chosen = sorted(selected,key=lambda j:(abs(df.t[j]-row.t),df.id[j]))[:3]
                gaps = [abs(df.t[j]-row.t) for j in chosen]
                expected = [len(chosen), *[sum(k in selected[j] for j in chosen) for k in ('x','y')],
                            df.loc[chosen,'a'].mean(), np.mean(gaps) if gaps else np.nan, min(gaps) if gaps else np.nan]
                np.testing.assert_allclose(out.iloc[i],expected,equal_nan=True)
            self.assertGreater(out.attrs['per_relation_cap_hit_fraction'],0)
            self.assertGreater(out.attrs['total_cap_hit_fraction'],0)

    def test_replication_tie_break(self):
        from fraud_a.hyperedges import replication_neighbor_features
        df = pd.DataFrame({'t':[5,4,6], 'id':[9,8,2], 'a':[0.,80.,20.], 'k':['x']*3})
        out = replication_neighbor_features(df,['k'],1,'pf',time_col='t',id_col='id',amount_col='a',per_relation_cap=1,total_cap=1)
        self.assertEqual(out.iloc[0, 2], 20.)
        self.assertGreater(out.attrs['per_relation_cap_hit_fraction'], 0)
