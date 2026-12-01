"""Label-free multi-key window neighborhoods.

Sorting costs O(K n log n); enumeration costs O(C), where C is the sum of
in-window candidates across keys (quadratic for dense groups). Future capped
selection may sort each candidate list, adding O(sum c log c) work. Memory is
O(K n + C) without a cap; with cap m it is O(K n m + n), including temporary
candidate lists. A cap bounds stored links, not the cost of inspecting windows.
Rows tied in distance under the future cap are ordered by time then input position.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _neighbors(df, keys, window_s, mode, time_col, cap=None):
    if mode not in ("pit", "future"):
        raise ValueError("mode must be 'pit' or 'future'")
    if not np.isfinite(window_s) or window_s < 0:
        raise ValueError("window_s must be finite and nonnegative")
    if cap is not None and (isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1):
        raise ValueError("max_group_size must be a positive integer or None")
    times = np.asarray(df[time_col], dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("times must be finite")
    neighbors = [{} for _ in range(len(df))]
    nkeys = np.zeros(len(df), dtype=int)
    hit = np.zeros(len(df), dtype=bool)
    for key in keys:
        codes, uniques = pd.factorize(df[key], sort=False)
        valid = np.flatnonzero(codes >= 0)
        ordered = valid[np.argsort(codes[valid], kind="stable")]
        boundaries = np.flatnonzero(np.diff(codes[ordered])) + 1
        for positions in np.split(ordered, boundaries) if len(ordered) else []:
            positions = positions[np.argsort(times[positions], kind="stable")]
            ts = times[positions]
            left = np.searchsorted(ts, ts - window_s, side="left")
            right = np.searchsorted(ts, ts if mode == "pit" else ts + window_s,
                                    side="left" if mode == "pit" else "right")
            for p, i in enumerate(positions):
                candidates = positions[left[p]:right[p]]
                candidates = candidates[candidates != i]
                if len(candidates):
                    nkeys[i] += 1
                if cap is not None and len(candidates) > cap:
                    hit[i] = True
                    if mode == "pit":
                        candidates = candidates[-cap:]
                    else:
                        order = np.lexsort((candidates, times[candidates], np.abs(times[candidates] - times[i])))
                        candidates = candidates[order[:cap]]
                for j in candidates:
                    neighbors[i][j] = neighbors[i].get(j, 0) + 1
    return neighbors, nkeys, hit


def multikey_neighbor_features(df, keys, window_s, mode, *, time_col, amount_col, max_group_size=None):
    """Return union-based neighbor features; cap-hit fraction is in result.attrs.

    nkeys counts nonempty groups before truncation. Amount means ignore missing
    amounts, and are NaN when no neighbor has a nonmissing amount.
    """
    neighbors, nkeys, hit = _neighbors(df, keys, window_s, mode, time_col, max_group_size)
    amounts = np.asarray(df[amount_col], dtype=float)
    rows = []
    for group, nk in zip(neighbors, nkeys):
        vals = amounts[list(group)]
        vals = vals[~np.isnan(vals)]
        rows.append((len(group), float(vals.mean()) if len(vals) else np.nan,
                     sum(count >= 2 for count in group.values()), nk))
    prefix = f"he_{mode}_{window_s}s"
    out = pd.DataFrame(rows, index=df.index, columns=[prefix + s for s in
                       ("_n", "_amt_mean", "_multikey_n", "_nkeys")])
    out.attrs["cap_hit_fraction"] = float(hit.mean()) if len(hit) else 0.0
    return out


def future_exposure(df, keys, window_s, *, time_col):
    """Count distinct same-time or later neighbors in the future window."""
    groups, _, _ = _neighbors(df, keys, window_s, "future", time_col)
    times = np.asarray(df[time_col], dtype=float)
    return pd.Series([sum(times[j] >= times[i] for j in group) for i, group in enumerate(groups)],
                     index=df.index, name="future_exposure", dtype=int)


def exposure_rate(counts):
    """Share of rows with positive exposure; NaN for an empty collection."""
    counts = np.asarray(counts)
    return float((counts > 0).mean()) if len(counts) else float("nan")
