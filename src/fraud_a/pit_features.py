"""Point-in-time (past-only) aggregate features.

Contract (tested in tests/test_pit_features.py):
- A row's features depend only on rows with a strictly earlier timestamp (same_time_rule = exclude).
- Adding, removing, or changing rows with timestamp >= t never changes features of rows at time < t
  (future-data invariance).
- Label-dependent features are NOT built here (main analysis is label-free). A delayed-label
  variant for the sensitivity analysis is a separate, later function (TODO at G2).

Stub scope (week 1): single-key counts and amount sums/means over trailing windows, plus
prior-count for cold-start grouping. Multi-key hyperedge features are added after G2.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .keys import add_composite_keys

_EPOCH = pd.Timestamp("2000-01-01")  # arbitrary anchor; only differences matter


def _as_time_index(seconds: pd.Series) -> pd.Series:
    return _EPOCH + pd.to_timedelta(seconds.astype("float64"), unit="s")


def single_key_window_features(df: pd.DataFrame, key: str, window_s: int, *, time_col: str,
                               amount_col: str) -> pd.DataFrame:
    """Per row: count, amount sum and amount mean of earlier rows with the same key value within
    [t - window_s, t). Rows with a missing key get NaN. Index of the result matches df."""
    prefix = f"pit_{key}_{window_s}s"
    out = pd.DataFrame(index=df.index, columns=[f"{prefix}_cnt", f"{prefix}_amt_sum", f"{prefix}_amt_mean"],
                       dtype="float64")
    work = df[[key, time_col, amount_col]].copy()
    work = work[work[key].notna()]
    if work.empty:
        return out
    work["_ts"] = _as_time_index(work[time_col])
    work["_row"] = work.index
    work = work.sort_values([key, "_ts", "_row"], kind="mergesort")
    win = f"{int(window_s)}s"
    # closed="left": window is [t - w, t), which also excludes rows sharing timestamp t.
    roll = work.groupby(key, sort=False).rolling(win, on="_ts", closed="left")[amount_col]
    cnt = roll.count().to_numpy()
    sm = roll.sum().to_numpy()
    rows = work["_row"].to_numpy()
    cnt = np.nan_to_num(cnt, nan=0.0)
    sm = np.where(cnt > 0, np.nan_to_num(sm, nan=0.0), 0.0)
    out.loc[rows, f"{prefix}_cnt"] = cnt
    out.loc[rows, f"{prefix}_amt_sum"] = sm
    out.loc[rows, f"{prefix}_amt_mean"] = np.where(cnt > 0, sm / np.where(cnt > 0, cnt, 1), np.nan)
    return out


def prior_count(df: pd.DataFrame, key: str, *, time_col: str) -> pd.Series:
    """Number of earlier rows (strictly earlier timestamp, unbounded history) with the same key."""
    if key == "card1+addr1" and key not in df:
        df = add_composite_keys(df)
    work = df[[key, time_col]].copy()
    res = pd.Series(np.nan, index=df.index, dtype="float64")
    work = work[work[key].notna()]
    if work.empty:
        return res
    # count rows per (key, time), then cumulative count of strictly earlier timestamps
    g = work.groupby([key, time_col], sort=True).size().rename("n").reset_index()
    g["prior"] = g.groupby(key)["n"].cumsum() - g["n"]
    merged = work.reset_index().merge(g[[key, time_col, "prior"]], on=[key, time_col], how="left")
    res.loc[merged["index"].to_numpy()] = merged["prior"].to_numpy(dtype="float64")
    return res


def build_features(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    d = cfg["data"]
    if "card1+addr1" in (*cfg["keys"]["single"], cfg["cold_start"]["key"]) and "card1+addr1" not in df and {"card1", "addr1"}.issubset(df.columns):
        df = add_composite_keys(df)
    parts = []
    for key in cfg["keys"]["single"]:
        if key not in df.columns:
            continue
        for w in cfg["windows"]["seconds"]:
            parts.append(single_key_window_features(df, key, w, time_col=d["time_col"], amount_col=d["amount_col"]))
    cs = cfg["cold_start"]["key"]
    if cs in df.columns:
        parts.append(prior_count(df, cs, time_col=d["time_col"]).rename(f"pit_{cs}_prior_cnt").to_frame())
    return pd.concat(parts, axis=1) if parts else pd.DataFrame(index=df.index)
