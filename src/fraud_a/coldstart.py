"""Cold-start group masks and fixed-threshold difference-in-differences."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .pit_features import prior_count
from .evaluate import _blocks, _bootstrap_indices, _ci, _inputs, _scores, rates_at_threshold


def cold_start_mask(prior_count, k):
    """Identify counts <= k; missing counts are False and can be counted with isna."""
    return np.asarray(pd.Series(prior_count).le(k).fillna(False), dtype=bool)


def cold_start_groups(prior_count, k):
    """Classify observed counts; retain missing combinations as missing."""
    counts = pd.Series(prior_count)
    result = np.full(len(counts), None, dtype=object)
    observed = counts.notna().to_numpy()
    result[observed] = np.where(counts[observed].to_numpy(dtype=float) <= k, "cold", "warm")
    return result


def count_missing_combo(group):
    return int(pd.isna(group).sum())


def warmup_mask(times, t_start, warmup_seconds):
    """Identify rows to exclude before the end of the warmup interval."""
    return np.asarray(times) < t_start + warmup_seconds


def cold_start_eval_groups(df, key_col, time_col, k, warmup_seconds, t_start=None, rows=None):
    """Classify evaluation rows using strictly earlier counts from the full frame.

    Missing combos and warmup exclusions are disjoint: missing combos take precedence.
    ``rows`` selects positional rows, as in the runner's saved prediction indices.
    """
    prior = prior_count(df.reset_index(drop=True), key_col, time_col=time_col).to_numpy()
    times = df[time_col].to_numpy()
    if t_start is None:
        t_start = df[time_col].min()
    selected = np.arange(len(df)) if rows is None else np.arange(len(df))[rows]
    prior, times = prior[selected], times[selected]
    missing = pd.isna(prior)
    warmup = ~missing & warmup_mask(times, t_start, warmup_seconds)
    groups = cold_start_groups(prior, k)
    groups[warmup] = None
    return groups, {"cold": int(np.sum(groups == "cold")),
                    "warm": int(np.sum(groups == "warm")),
                    "missing_combo": int(missing.sum()),
                    "excluded_warmup": int(warmup.sum())}


def did_recall(y, score_base, score_aug, thr_base, thr_aug, group):
    """Compare gains for cold and warm groups at fixed model-specific thresholds.

    Group accepts booleans (True=cold) or strings 'cold' and 'warm'. Missing
    groups are excluded and counted in n_missing_group.
    """
    y, base, aug, group = _inputs(y, score_base, score_aug, group)
    base, aug = _scores(base), _scores(aug)
    missing = pd.isna(group)
    cold = np.zeros(len(group), dtype=bool)
    warm = np.zeros(len(group), dtype=bool)
    for i, value in enumerate(group):
        if missing[i]:
            continue
        if isinstance(value, (bool, np.bool_)):
            cold[i], warm[i] = bool(value), not bool(value)
        elif value == "cold":
            cold[i] = True
        elif value == "warm":
            warm[i] = True
        else:
            raise ValueError("group must contain cold/warm or boolean values")
    result = {"n_missing_group": int(missing.sum())}
    for name, mask in (("cold", cold), ("warm", warm)):
        r_base = rates_at_threshold(y[mask], base[mask], thr_base)
        r_aug = rates_at_threshold(y[mask], aug[mask], thr_aug)
        result[name] = {"recall_base": r_base["recall"], "fpr_base": r_base["fpr"],
                        "recall_aug": r_aug["recall"], "fpr_aug": r_aug["fpr"],
                        "gain": r_aug["recall"] - r_base["recall"], "n_pos": r_base["n_pos"]}
    result["did"] = result["cold"]["gain"] - result["warm"]["gain"]
    return result


def did_block_bootstrap(y, score_base, score_aug, thr_base, thr_aug, group, block_id, n_boot, seed, alpha=0.05):
    """Paired whole-block bootstrap of DiD; skip samples missing group positives."""
    y, base, aug, group = _inputs(y, score_base, score_aug, group)
    point = did_recall(y, base, aug, thr_base, thr_aug, group)["did"]
    blocks = _blocks(block_id, len(y))
    values, skipped = [], 0
    for idx in _bootstrap_indices(blocks, n_boot, seed, alpha):
        result = did_recall(y[idx], base[idx], aug[idx], thr_base, thr_aug, group[idx])
        if not result["cold"]["n_pos"] or not result["warm"]["n_pos"]:
            skipped += 1
        else:
            values.append(result["did"])
    return {"did": point, "ci": _ci(values, alpha), "n_blocks": len(blocks), "n_skipped": skipped}
