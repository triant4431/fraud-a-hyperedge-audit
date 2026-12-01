"""Future-data invariance check, usable both in unit tests (synthetic data) and on real data.

check_future_invariance(df, cutoff, builder, perturb):
  1. features_full = builder(df)
  2. df2 = perturb(df, cutoff): any change restricted to rows with time >= cutoff
     (append synthetic rows, drop rows, shuffle amounts/keys of future rows)
  3. features_pert = builder(df2)
  4. For every original row with time < cutoff, features must be bit-identical (NaN == NaN).
Returns the number of past rows checked and the list of mismatching (row, column) pairs.
"""
from __future__ import annotations

from typing import Callable

import pandas as pd


def check_future_invariance(df: pd.DataFrame, cutoff: float, time_col: str,
                            builder: Callable[[pd.DataFrame], pd.DataFrame],
                            perturb: Callable[[pd.DataFrame, float], pd.DataFrame]):
    full = builder(df)
    df2 = perturb(df.copy(), cutoff)
    past_idx = df.index[df[time_col] < cutoff]
    if not df2.loc[df2.index.intersection(past_idx)].equals(df.loc[past_idx]):
        raise AssertionError("perturb modified past rows; invariance test is invalid")
    pert = builder(df2)
    a = full.loc[past_idx].sort_index()
    b = pert.loc[past_idx, a.columns].sort_index()
    diff = ~((a == b) | (a.isna() & b.isna()))
    bad = [(r, c) for c in diff.columns for r in diff.index[diff[c]]]
    return len(past_idx), bad
