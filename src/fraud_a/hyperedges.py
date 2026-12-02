"""Label-free multi-key window neighborhoods.

Uncapped single-key aggregation uses sorted bounds and direct sums. Multi-key
aggregation retains sorted groups and bounds, and materializes candidates for
only one row at a time. Capped selection retains its bounded neighbor graph.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from fractions import Fraction

RISKY_WINDOW_FALLBACKS = 0


def _normalize_keys(keys):
    keys = tuple(keys)
    if not keys or any(not isinstance(key, str) for key in keys) or len(set(keys)) != len(keys):
        raise ValueError('keys must be nonempty, unique strings')
    return keys


def _range_sums(values, starts, ends):
    """Sum independent half-open ranges, with bounded index buffers."""
    values = np.append(values, 0.)
    result = np.zeros(len(starts), dtype=float)
    for offset in range(0, len(starts), 16384):
        a, b = starts[offset:offset + 16384], ends[offset:offset + 16384]
        valid = a < b
        if not valid.any():
            continue
        indices = np.empty(2 * valid.sum(), dtype=np.intp)
        indices[::2] = a[valid]
        indices[1::2] = b[valid]
        with np.errstate(invalid='ignore', over='ignore'):
            result[offset:offset + len(a)][valid] = np.add.reduceat(values, indices)[::2]
    return result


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


def _features_reference(df, keys, window_s, mode, *, time_col, amount_col, max_group_size=None):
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


def multikey_neighbor_features(df, keys, window_s, mode, *, time_col, amount_col, max_group_size=None):
    """Aggregate uncapped windows without retaining the neighbor graph."""
    global RISKY_WINDOW_FALLBACKS
    RISKY_WINDOW_FALLBACKS = 0
    keys = _normalize_keys(keys)
    if max_group_size is not None or not len(df):
        return _features_reference(df, keys, window_s, mode, time_col=time_col,
                                   amount_col=amount_col, max_group_size=max_group_size)
    normalized = "pf" if mode == "future" else mode
    if normalized not in ("pit", "fo", "pf"):
        raise ValueError("mode must be pit, fo, or pf")
    if not np.isfinite(window_s) or window_s < 0:
        raise ValueError("window_s must be finite and nonnegative")
    times = np.asarray(df[time_col], dtype=float)
    if not np.isfinite(times).all():
        raise ValueError("times must be finite")
    amounts = np.asarray(df[amount_col], dtype=float)
    n = len(df)
    counts = np.zeros(n, dtype=int)
    multi = np.zeros(n, dtype=int)
    nkeys = np.zeros(n, dtype=int)
    means = np.full(n, np.nan)
    # Store only O(keys * rows) bounds and sorted positions.
    relations = []
    for key in keys:
        codes, _ = pd.factorize(df[key], sort=False)
        valid = np.flatnonzero(codes >= 0)
        ordered = valid[np.argsort(codes[valid], kind="stable")]
        boundaries = np.flatnonzero(np.diff(codes[ordered])) + 1
        groups = []
        for positions in np.split(ordered, boundaries) if len(ordered) else []:
            positions = positions[np.argsort(times[positions], kind="stable")]
            ts = times[positions]
            left = np.searchsorted(ts, ts - window_s, side="left")
            pe = np.searchsorted(ts, ts, side="left")
            fs = np.searchsorted(ts, ts, side="right")
            right = np.searchsorted(ts, ts + window_s, side="right")
            if normalized == "pit":
                right = fs
            elif normalized == "fo":
                left = pe
            sizes = pe - left + right - fs
            nkeys[positions] += sizes > 0
            if len(keys) == 1:
                counts[positions] = sizes
                vals = amounts[positions]
                present = ~np.isnan(vals)
                finite = np.isfinite(vals)
                clean = np.where(finite, vals, 0.)
                nums = np.r_[0, np.cumsum(present)]
                def window_count(mask):
                    prefix = np.r_[0, np.cumsum(mask, dtype=np.int64)]
                    return prefix[pe] - prefix[left] + prefix[right] - prefix[fs]
                posinf = window_count(np.isposinf(vals))
                neginf = window_count(np.isneginf(vals))
                # Large values also need exact division after summation: even
                # without cancellation an intermediate rounding can alter it.
                huge = window_count(finite & (np.abs(vals) > 1e15))
                negative = window_count(finite & (vals < 0))
                positive = window_count(finite & (vals > 0))
                with np.errstate(invalid='ignore', over='ignore'):
                    total = _range_sums(clean, left, pe) + _range_sums(clean, fs, right)
                    absolute = _range_sums(np.abs(clean), left, pe) + _range_sums(np.abs(clean), fs, right)
                number = nums[pe] - nums[left] + nums[right] - nums[fs]
                group_means = np.full(len(positions), np.nan)
                with np.errstate(invalid='ignore', over='ignore'):
                    np.divide(total, number, out=group_means, where=number != 0)
                    risky = ((posinf + neginf > 0) | ~np.isfinite(total) | (huge > 0)
                             | ((negative > 0) & (positive > 0) &
                                (absolute * (2.0 ** -52) * number > 1e-12 * np.abs(total)))
                             | ((total == 0) & (absolute > 0)))
                for p in np.flatnonzero(risky):
                    if posinf[p] or neginf[p]:
                        group_means[p] = np.nan if posinf[p] and neginf[p] else (np.inf if posinf[p] else -np.inf)
                    elif number[p]:
                        neighbors = np.concatenate((vals[left[p]:pe[p]], vals[fs[p]:right[p]]))
                        exact = sum((Fraction.from_float(float(x)) for x in neighbors if not np.isnan(x)), Fraction())
                        group_means[p] = float(exact / int(number[p]))
                RISKY_WINDOW_FALLBACKS += int(np.count_nonzero(risky))
                means[positions] = group_means
            else:
                groups.append((positions, left, pe, fs, right))
        if len(keys) > 1:
            # Map each row to its two contiguous ranges in its sorted group.
            lookup = [None] * n
            for positions, left, pe, fs, right in groups:
                for p, i in enumerate(positions):
                    lookup[i] = (positions, left[p], pe[p], fs[p], right[p])
            relations.append(lookup)
    if len(keys) > 1:
        # One row is a bounded batch; discard its candidates immediately.
        for i in range(n):
            slices = []
            for lookup in relations:
                item = lookup[i]
                if item is not None:
                    positions, left, pe, fs, right = item
                    slices.extend((positions[left:pe], positions[fs:right]))
            if slices:
                candidates = np.concatenate(slices)
                unique, multiplicity = np.unique(candidates, return_counts=True)
                counts[i] = len(unique)
                multi[i] = np.count_nonzero(multiplicity >= 2)
                vals = amounts[unique]
                vals = vals[~np.isnan(vals)]
                if len(vals):
                    means[i] = vals.mean()
    prefix = f"he_{mode}_{window_s}s"
    out = pd.DataFrame({prefix + "_n": counts, prefix + "_amt_mean": means,
                        prefix + "_multikey_n": multi, prefix + "_nkeys": nkeys}, index=df.index)
    out.attrs["cap_hit_fraction"] = 0.0
    return out


def future_exposure(df, keys, window_s, *, time_col):
    """Count distinct strictly later neighbors in the future window."""
    groups, _, _ = _neighbors(df, _normalize_keys(keys), window_s, "fo", time_col)
    return pd.Series([len(group) for group in groups],
                     index=df.index, name="future_exposure", dtype=int)


def exposure_rate(counts):
    """Share of rows with positive exposure; NaN for an empty collection."""
    counts = np.asarray(counts)
    return float((counts > 0).mean()) if len(counts) else float("nan")


def _replication_features(df, keys, window_s, mode, *, time_col, id_col, amount_col,
                                  per_relation_cap=10, total_cap=50, _reference=False):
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
            if _reference:
                candidates = sorted(candidates, key=lambda j: (abs(times[j] - times[i]), ids[j]))
            elif len(candidates):
                distances = np.abs(times[candidates] - times[i])
                if len(candidates) > per_relation_cap:
                    cutoff = np.partition(distances, per_relation_cap - 1)[per_relation_cap - 1]
                    keep = distances <= cutoff
                    candidates, distances = candidates[keep], distances[keep]
                candidates = candidates[np.lexsort((ids[candidates], distances))]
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


def replication_neighbor_features(df, keys, window_s, mode, **kwargs):
    return _replication_features(df, _normalize_keys(keys), window_s, mode, **kwargs)


def _replication_reference(df, keys, window_s, mode, **kwargs):
    return _replication_features(df, keys, window_s, mode, _reference=True, **kwargs)
