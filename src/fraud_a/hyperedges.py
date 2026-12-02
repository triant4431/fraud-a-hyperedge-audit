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
    if mode == "future":
        mode = "pf"
    if mode not in ("pit", "fo", "pf"):
        raise ValueError("mode must be pit, fo, or pf")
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
            past_end = np.searchsorted(ts, ts, side="left")
            future_start = np.searchsorted(ts, ts, side="right")
            right = np.searchsorted(ts, ts + window_s, side="right")
            for p, i in enumerate(positions):
                past = positions[left[p]:past_end[p]]
                future = positions[future_start[p]:right[p]]
                candidates = past if mode == "pit" else future if mode == "fo" else np.concatenate((past, future))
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
    """Count distinct strictly later neighbors in the future window."""
    groups, _, _ = _neighbors(df, keys, window_s, "fo", time_col)
    return pd.Series([len(group) for group in groups],
                     index=df.index, name="future_exposure", dtype=int)


def exposure_rate(counts):
    """Share of rows with positive exposure; NaN for an empty collection."""
    counts = np.asarray(counts)
    return float((counts > 0).mean()) if len(counts) else float("nan")


def replication_neighbor_features(df, keys, window_s, mode, *, time_col, id_col, amount_col,
                                  per_relation_cap=10, total_cap=50):
    """Aggregate capped per-relation selections, then cap their distinct union.

    Relation counts describe the final retained union's selected relations.
    Cap-hit fractions count rows where truncation actually occurred.
    """
    if mode == "future":
        mode = "pf"
    if mode not in ("pit", "pf"):
        raise ValueError("replication mode must be pit or pf")
    for cap in (per_relation_cap, total_cap):
        if isinstance(cap, bool) or not isinstance(cap, (int, np.integer)) or cap < 1:
            raise ValueError("caps must be positive integers")
    if not np.isfinite(window_s) or window_s < 0:
        raise ValueError("window_s must be finite and nonnegative")
    times = np.asarray(df[time_col], dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("times must be finite")
    ids = np.asarray(df[id_col])
    amounts = np.asarray(df[amount_col], dtype=float)
    # Keep sorted positions per relation group, without materializing all links.
    relations = []
    for key in keys:
        codes, _ = pd.factorize(df[key], sort=False)
        groups = {}
        valid = np.flatnonzero(codes >= 0)
        ordered = valid[np.argsort(codes[valid], kind="stable")]
        boundaries = np.flatnonzero(np.diff(codes[ordered])) + 1
        for positions in np.split(ordered, boundaries) if len(ordered) else []:
            code = codes[positions[0]]
            groups[code] = positions[np.argsort(times[positions], kind="stable")]
        relations.append((codes, groups))
    rows, relation_hits, total_hits = [], [], []
    for i in range(len(df)):
        selected = {}
        hit = False
        for key, (codes, groups) in zip(keys, relations):
            if codes[i] < 0:
                continue
            positions = groups[codes[i]]
            ts = times[positions]
            left = np.searchsorted(ts, times[i] - window_s, side="left")
            past_end = np.searchsorted(ts, times[i], side="left")
            future_start = np.searchsorted(ts, times[i], side="right")
            right = np.searchsorted(ts, times[i] + window_s, side="right")
            candidates = positions[left:past_end]
            if mode == "pf":
                candidates = np.concatenate((candidates, positions[future_start:right]))
            hit |= len(candidates) > per_relation_cap
            candidates = sorted(candidates, key=lambda j: (abs(times[j] - times[i]), ids[j]))
            for j in candidates[:per_relation_cap]:
                selected.setdefault(j, set()).add(key)
        ordered = sorted(selected, key=lambda j: (abs(times[j] - times[i]), ids[j]))
        total_hits.append(len(ordered) > total_cap)
        ordered = ordered[:total_cap]
        vals = amounts[ordered]
        vals = vals[~np.isnan(vals)]
        gaps = np.abs(times[ordered] - times[i])
        rows.append([len(ordered), *[sum(key in selected[j] for j in ordered) for key in keys],
                     float(vals.mean()) if len(vals) else np.nan,
                     float(gaps.mean()) if len(gaps) else np.nan,
                     float(gaps.min()) if len(gaps) else np.nan])
        relation_hits.append(hit)
    prefix = f"rep_{mode}_{window_s}s"
    columns = [prefix + "_n", *[prefix + "_" + key + "_n" for key in keys],
               prefix + "_amt_mean", prefix + "_gap_mean", prefix + "_gap_min"]
    out = pd.DataFrame(rows, index=df.index, columns=columns)
    out.attrs["per_relation_cap_hit_fraction"] = float(np.mean(relation_hits)) if relation_hits else 0.0
    out.attrs["total_cap_hit_fraction"] = float(np.mean(total_hits)) if total_hits else 0.0
    return out
