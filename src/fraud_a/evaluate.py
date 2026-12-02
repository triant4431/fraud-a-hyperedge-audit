"""Evaluation utilities for fixed operating thresholds and paired time blocks."""
from __future__ import annotations

import numpy as np
import pandas as pd


MAIN_PAIR = ("card1", "DeviceInfo")
SECONDARY_PAIRS = (("addr1", "DeviceInfo"), ("P_emaildomain", "DeviceInfo"),
                   ("card1", "addr1"), ("card1", "P_emaildomain"))
PAIR_ALPHA = 0.05


def bonferroni_alpha(alpha, m):
    """Return the per-comparison alpha for m comparisons."""
    if not 0 < alpha < 1 or isinstance(m, (bool, np.bool_)) or not isinstance(m, (int, np.integer)) or m < 1:
        raise ValueError("alpha must be in (0, 1) and m must be a positive integer")
    return alpha / m


def pair_alpha(a, b):
    """Return the preregistered alpha for an ordered pair of keys."""
    if (a, b) == MAIN_PAIR:
        return PAIR_ALPHA
    if (a, b) in SECONDARY_PAIRS:
        return bonferroni_alpha(PAIR_ALPHA, len(SECONDARY_PAIRS))
    raise ValueError("unknown ordered pair")


def _inputs(y, *arrays):
    y = np.asarray(y)
    arrays = tuple(np.asarray(a) for a in arrays)
    if y.ndim != 1 or any(a.ndim != 1 or len(a) != len(y) for a in arrays):
        raise ValueError("inputs must be one-dimensional and have the same length")
    if not np.isin(y, [0, 1]).all():
        raise ValueError("y must be binary")
    return (y, *arrays)


def _scores(score):
    score = np.asarray(score, dtype=float)
    if not np.isfinite(score).all():
        raise ValueError("scores must be finite")
    return score


def average_precision(y, score):
    """Step-wise average precision, grouping equal scores before each step."""
    y, score = _inputs(y, score)
    score = _scores(score)
    positives = int(y.sum())
    if not positives:
        return float("nan")
    order = np.argsort(-score, kind="stable")
    ys, ss = y[order], score[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(y) - 1]
    tp = np.cumsum(ys)[ends]
    return float(np.sum(np.diff(np.r_[0, tp]) / positives * tp / (ends + 1)))


def threshold_at_fpr(y_valid, score_valid, fpr):
    """Smallest float threshold meeting validation FPR, with ties kept together.

    The threshold is just above the highest negative score that cannot be
    included. If all negatives may be included it is negative infinity.
    Requires at least one validation negative and finite scores.
    """
    y, score = _inputs(y_valid, score_valid)
    score = _scores(score)
    if not np.isfinite(fpr) or not 0 <= fpr <= 1:
        raise ValueError("fpr must be between 0 and 1")
    neg = np.sort(score[y == 0])[::-1]
    if not len(neg):
        raise ValueError("validation data must contain negatives")
    allowed = int(np.floor(fpr * len(neg)))
    if allowed == len(neg):
        return float("-inf")
    return float(np.nextafter(neg[allowed], np.inf))


def threshold_at_f1(y_valid, score_valid):
    """Maximize validation F1 over distinct scores, breaking ties upward."""
    y, score = _inputs(y_valid, score_valid)
    score = _scores(score)
    if not len(y):
        raise ValueError("inputs must be non-empty")
    positives = int(y.sum())
    if not positives:
        return float("inf")
    order = np.argsort(-score, kind="stable")
    ys, ss = y[order], score[order]
    ends = np.r_[np.flatnonzero(ss[1:] != ss[:-1]), len(y) - 1]
    counts = np.cumsum(ys)[ends]
    best_num, best_den, best_threshold = -1, 1, None
    for end, tp in zip(ends, counts):
        num, den = 2 * int(tp), int(end) + 1 + positives
        if num * best_den > best_num * den:
            best_num, best_den, best_threshold = num, den, float(ss[end])
    return best_threshold


def classification_at_threshold(y, score, threshold):
    """Return confusion counts and positive-class metrics at a fixed cutoff."""
    y, score = _inputs(y, score)
    score = _scores(score)
    if not len(y) or np.isnan(threshold):
        raise ValueError("inputs must be non-empty and threshold must not be NaN")
    flagged = score >= threshold
    tp = int(np.sum(flagged & (y == 1)))
    fp = int(np.sum(flagged & (y == 0)))
    fn = int(np.sum(~flagged & (y == 1)))
    tn = int(np.sum(~flagged & (y == 0)))
    n = tp + fp
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "n_flagged": n,
            "precision": tp / n if n else float("nan"),
            "recall": tp / (tp + fn) if tp + fn else float("nan"),
            "fpr": fp / (fp + tn) if fp + tn else float("nan"),
            "f1": 2 * tp / (2 * tp + fp + fn) if n and 2 * tp + fp + fn else 0.0,
            "prevalence": (tp + fn) / len(y)}


def rates_at_threshold(y, score, thr):
    """Recall and FPR at score >= thr; undefined rates are NaN."""
    y, score = _inputs(y, score)
    score = _scores(score)
    flagged = score >= thr
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    return {"recall": float(flagged[y == 1].mean()) if n_pos else float("nan"),
            "fpr": float(flagged[y == 0].mean()) if n_neg else float("nan"),
            "n_pos": n_pos, "n_neg": n_neg, "n_flagged": int(flagged.sum())}


def block_ids(times, block_seconds):
    """Return floor(time / block_seconds), using the same origin as times."""
    times = np.asarray(times, dtype=float)
    if times.ndim != 1 or not np.isfinite(times).all() or not np.isfinite(block_seconds) or block_seconds <= 0:
        raise ValueError("times must be finite and block_seconds positive")
    return np.floor(times / block_seconds).astype(np.int64)


def _blocks(block_id, n):
    ids = np.asarray(block_id)
    if ids.ndim != 1 or len(ids) != n or pd.isna(ids).any():
        raise ValueError("block_id must have one nonmissing value per row")
    codes, unique = pd.factorize(ids, sort=False)
    if not len(unique):
        raise ValueError("at least one block is required")
    return [np.flatnonzero(codes == i) for i in range(len(unique))]


def _bootstrap_indices(blocks, n_boot, seed, alpha):
    if not isinstance(n_boot, (int, np.integer)) or n_boot <= 0 or not 0 < alpha < 1:
        raise ValueError("n_boot must be positive and alpha must be in (0, 1)")
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        yield np.concatenate([blocks[i] for i in rng.integers(0, len(blocks), len(blocks))])


def _ci(values, alpha):
    if not len(values):
        return (float("nan"), float("nan"))
    return tuple(float(x) for x in np.quantile(values, [alpha / 2, 1 - alpha / 2]))


def paired_block_bootstrap(y, score_a, score_b, thr_a, thr_b, block_id, n_boot, seed, alpha=0.05):
    """Paired block bootstrap of recall differences with fixed thresholds."""
    y, a, b = _inputs(y, score_a, score_b)
    a, b = _scores(a), _scores(b)
    blocks = _blocks(block_id, len(y))
    ra = rates_at_threshold(y, a, thr_a)["recall"]
    rb = rates_at_threshold(y, b, thr_b)["recall"]
    vals_a, vals_b = [], []
    skipped = 0
    for idx in _bootstrap_indices(blocks, n_boot, seed, alpha):
        pos = y[idx] == 1
        if not pos.any():
            skipped += 1
            continue
        vals_a.append(float((a[idx][pos] >= thr_a).mean()))
        vals_b.append(float((b[idx][pos] >= thr_b).mean()))
    diff = np.asarray(vals_a) - np.asarray(vals_b)
    return {"diff": ra - rb, "ci": _ci(diff, alpha), "recall_a": ra, "recall_b": rb,
            "recall_a_ci": _ci(vals_a, alpha), "recall_b_ci": _ci(vals_b, alpha),
            "n_blocks": len(blocks), "n_skipped": skipped}


def leak_contrast_bootstrap(y, pf_a, po_a, pf_b, po_b, thr_pf_a, thr_po_a,
                            thr_pf_b, thr_po_b, block_id, n_boot, seed, alpha=0.05):
    """Bootstrap (recall PF_a - recall PO_a) - (recall PF_b - recall PO_b).

    Thresholds are fixed from validation; all four models share each block resample.
    """
    y, *scores = _inputs(y, pf_a, po_a, pf_b, po_b)
    scores = [_scores(score) for score in scores]
    thresholds = (thr_pf_a, thr_po_a, thr_pf_b, thr_po_b)
    if any(np.isnan(thr) for thr in thresholds):
        raise ValueError("thresholds must not be NaN")
    blocks = _blocks(block_id, len(y))
    recalls = [rates_at_threshold(y, score, thr)["recall"]
               for score, thr in zip(scores, thresholds)]
    values = []
    skipped = 0
    for idx in _bootstrap_indices(blocks, n_boot, seed, alpha):
        pos_idx = idx[y[idx] == 1]
        if not len(pos_idx):
            skipped += 1
            continue
        rs = [float((score[pos_idx] >= thr).mean())
              for score, thr in zip(scores, thresholds)]
        values.append((rs[0] - rs[1]) - (rs[2] - rs[3]))
    return {"diff": (recalls[0] - recalls[1]) - (recalls[2] - recalls[3]),
            "ci": _ci(values, alpha), "recall_pf_a": recalls[0],
            "recall_po_a": recalls[1], "recall_pf_b": recalls[2],
            "recall_po_b": recalls[3], "n_blocks": len(blocks),
            "n_skipped": skipped, "alpha": alpha}


def decide_h_a1(ci_low, ci_high, supported_if_ci_lower_gt=0.02, equivalence_band=0.01):
    """Apply support, equivalence, positive-but-uncertain, then inconclusive rules."""
    if np.isnan(ci_low) or np.isnan(ci_high) or ci_low > ci_high:
        raise ValueError("CI bounds must be ordered and not NaN")
    if ci_low > supported_if_ci_lower_gt:
        return "supported_ge_threshold"
    if -equivalence_band <= ci_low and ci_high <= equivalence_band:
        return "no_practical_difference"
    if ci_low > 0:
        return "leak_present_size_uncertain"
    return "inconclusive"


def decide_h_a1_or_unavailable(ci_low, ci_high, supported_if_ci_lower_gt=0.02, equivalence_band=0.01):
    """Apply the decision rule, marking undefined or inverted intervals unavailable."""
    if np.isnan(ci_low) or np.isnan(ci_high) or ci_low > ci_high:
        return "inconclusive", True
    return decide_h_a1(ci_low, ci_high, supported_if_ci_lower_gt, equivalence_band), False
