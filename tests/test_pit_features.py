import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fraud_a.config import load_config  # noqa: E402
from fraud_a.invariance import check_future_invariance  # noqa: E402
from fraud_a.pit_features import build_features, prior_count, single_key_window_features  # noqa: E402
from fraud_a.split import assign_split, time_boundaries  # noqa: E402

CFG = load_config(ROOT / "configs" / "experiment.toml")


def synth(n=400, seed=0):
    rng = np.random.default_rng(seed)
    t = np.sort(rng.integers(0, 30 * 86400, size=n)).astype("int64")
    t[10:13] = t[10]  # force a same-timestamp group
    return pd.DataFrame({
        "TransactionID": np.arange(n),
        "TransactionDT": t,
        "TransactionAmt": rng.gamma(2.0, 50.0, size=n).round(2),
        "card1": rng.choice([1, 2, 3, 4, None], size=n),
        "DeviceInfo": rng.choice(["a", "b", None], size=n),
        "P_emaildomain": rng.choice(["x.com", "y.com"], size=n),
        "addr1": rng.choice([100.0, 200.0, np.nan], size=n),
        "isFraud": rng.integers(0, 2, size=n),
    })


def brute(df, key, w):
    out = []
    for _, r in df.iterrows():
        if pd.isna(r[key]):
            out.append((np.nan, np.nan))
            continue
        m = (df[key] == r[key]) & (df["TransactionDT"] < r["TransactionDT"]) & (df["TransactionDT"] >= r["TransactionDT"] - w)
        out.append((float(m.sum()), float(df.loc[m, "TransactionAmt"].sum())))
    return out


class TestPIT(unittest.TestCase):
    def test_matches_bruteforce_and_excludes_same_time(self):
        df = synth(200)
        for key in ["card1", "DeviceInfo"]:
            f = single_key_window_features(df, key, 86400, time_col="TransactionDT", amount_col="TransactionAmt")
            exp = brute(df, key, 86400)
            for i, (c, s) in zip(df.index, exp):
                if np.isnan(c):
                    self.assertTrue(np.isnan(f.loc[i].iloc[0]))
                else:
                    self.assertEqual(f.loc[i].iloc[0], c)
                    self.assertAlmostEqual(f.loc[i].iloc[1], s, places=6)

    def test_prior_count_strictly_earlier(self):
        df = synth(200)
        pc = prior_count(df, "card1", time_col="TransactionDT")
        for i, r in df.iterrows():
            if pd.isna(r["card1"]):
                self.assertTrue(np.isnan(pc[i]))
            else:
                self.assertEqual(pc[i], float(((df["card1"] == r["card1"]) & (df["TransactionDT"] < r["TransactionDT"])).sum()))

    def test_future_invariance(self):
        df = synth(400, seed=1)
        cutoff = float(df["TransactionDT"].quantile(0.6))

        def perturb(d, c):
            fut = d["TransactionDT"] >= c
            d.loc[fut, "TransactionAmt"] = d.loc[fut, "TransactionAmt"][::-1].to_numpy()
            d.loc[fut, "card1"] = 1
            d = d.drop(d.index[fut][::3])
            extra = d[d["TransactionDT"] >= c].head(20).copy()
            extra.index = extra.index + 10_000
            return pd.concat([d, extra])

        n, bad = check_future_invariance(df, cutoff, "TransactionDT", lambda d: build_features(d, CFG), perturb)
        self.assertGreater(n, 0)
        self.assertEqual(bad, [])

    def test_split_no_timestamp_straddles(self):
        df = synth(400, seed=2)
        t1, t2 = time_boundaries(df["TransactionDT"], 0.6, 0.2)
        s = assign_split(df["TransactionDT"], t1, t2)
        for ts, grp in s.groupby(df["TransactionDT"]):
            self.assertEqual(grp.nunique(), 1, ts)
        order = {"train": 0, "valid": 1, "test": 2}
        self.assertTrue((s.map(order).groupby(df["TransactionDT"]).first().diff().dropna() >= 0).all())


if __name__ == "__main__":
    unittest.main()

class TestCompositePIT(unittest.TestCase):
    def test_build_composite_and_missing(self):
        df = pd.DataFrame({'card1':[1,1,1], 'addr1':[2,2,np.nan], 'TransactionDT':[0,1,2], 'TransactionAmt':[1.,2.,3.]})
        result = build_features(df, CFG)
        self.assertEqual(result['pit_card1+addr1_prior_cnt'].iloc[1], 1)
        self.assertTrue(np.isnan(result['pit_card1+addr1_prior_cnt'].iloc[2]))
        self.assertNotIn('card1+addr1', df)
