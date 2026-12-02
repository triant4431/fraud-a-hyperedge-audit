"""Synthetic leakage audit and a small NumPy-only logistic baseline."""
from __future__ import annotations

import numpy as np
import pandas as pd

from . import evaluate, split, keys as key_utils
from .hyperedges import exposure_rate, future_exposure, multikey_neighbor_features


class NumpyLogisticRegression:
    """Median-imputed, standardized L2 logistic regression with missing indicators."""
    def __init__(self, *, iterations=500, learning_rate=0.2, l2=0.01, seed=0):
        self.iterations, self.learning_rate, self.l2, self.seed = iterations, learning_rate, l2, seed

    def _transform(self, X):
        x = np.asarray(X, dtype=float)
        missing = np.isnan(x)
        x = np.where(missing, self.medians_, x)
        x = np.column_stack((x, missing.astype(float)))
        return (x - self.mean_) / self.scale_

    def fit(self, X, y):
        x = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        self.medians_ = np.array([np.median(col[~np.isnan(col)]) if np.any(~np.isnan(col)) else 0.
                                  for col in x.T])
        missing = np.isnan(x)
        x = np.column_stack((np.where(missing, self.medians_, x), missing.astype(float)))
        self.mean_, self.scale_ = x.mean(axis=0), x.std(axis=0)
        self.scale_[self.scale_ == 0] = 1
        x = (x - self.mean_) / self.scale_
        rng = np.random.default_rng(self.seed)
        self.coef_ = rng.normal(0, 0.001, x.shape[1])
        self.intercept_ = 0.
        for _ in range(self.iterations):
            z = np.clip(x @ self.coef_ + self.intercept_, -35, 35)
            err = 1 / (1 + np.exp(-z)) - y
            self.coef_ -= self.learning_rate * (x.T @ err / len(y) + self.l2 * self.coef_)
            self.intercept_ -= self.learning_rate * err.mean()
        return self

    def predict_proba(self, X):
        z = np.clip(self._transform(X) @ self.coef_ + self.intercept_, -35, 35)
        p = 1 / (1 + np.exp(-z))
        return np.column_stack((1 - p, p))


def check_no_label_in_features(label, base_feature_cols, keys, other_cols=()):
    """Raise if the label column is used as a base feature, key, time or amount column."""
    bad = [c for c in (*base_feature_cols, *keys, *other_cols) if c == label]
    if bad:
        raise ValueError(f"label column {label!r} must not be a feature or key")


def run_leakage_audit(df, cfg, *, keys, window_s, base_feature_cols=(), model_factory=None, seed=0, n_boot=2000):
    """Fit separately by mode; bootstrap test recall differences at fixed thresholds.

    model_factory is a zero-argument callable returning fit/predict_proba estimator.
    Features are constructed on the full frame, including across split boundaries.
    """
    data, scfg, ecfg = cfg['data'], cfg['split'], cfg['eval']
    time, label, amount = data['time_col'], data['label_col'], data['amount_col']
    t1, t2 = split.scheme_boundaries(df[time], 'main')
    groups = split.assign_split(df[time], t1, t2).to_numpy()
    train, valid, test = (groups == name for name in ('train', 'valid', 'test'))
    check_no_label_in_features(label, base_feature_cols, keys, (time, amount))
    if 'card1+addr1' in keys:
        df = key_utils.add_composite_keys(df)
    y = df[label].to_numpy()
    results, scores, thresholds = {}, {}, {}
    for mode in ('pit', 'pf'):
        features = multikey_neighbor_features(df, keys, window_s, mode, time_col=time, amount_col=amount)
        X = np.column_stack((df[list(base_feature_cols)].to_numpy(dtype=float), features.to_numpy(dtype=float)))
        model = model_factory() if model_factory is not None else NumpyLogisticRegression(seed=seed)
        model.fit(X[train], y[train])
        valid_scores = np.asarray(model.predict_proba(X[valid]))[:, 1]
        thresholds[mode] = evaluate.threshold_at_fpr(y[valid], valid_scores, ecfg['fpr_target'])
        scores[mode] = np.asarray(model.predict_proba(X[test]))[:, 1]
        rates = evaluate.rates_at_threshold(y[test], scores[mode], thresholds[mode])
        results[mode] = {**rates, 'ap': evaluate.average_precision(y[test], scores[mode]),
                         'threshold': thresholds[mode]}
    boot = evaluate.paired_block_bootstrap(y[test], scores['pf'], scores['pit'],
        thresholds['pf'], thresholds['pit'], evaluate.block_ids(df.loc[test, time], ecfg['block_seconds']), n_boot, seed)
    hyp = cfg['hypotheses']
    decision, ci_unavailable = evaluate.decide_h_a1_or_unavailable(*boot['ci'], hyp['h_a1_supported_if_ci_lower_gt'], hyp['equivalence_band'])
    exposure = future_exposure(df, keys, window_s, time_col=time)
    return {'pit': results['pit'], 'future': results['pf'], 'pf': results['pf'], 'bootstrap': boot,
            'decision': decision, 'ci_unavailable': ci_unavailable, 'exposure_rate': exposure_rate(exposure.to_numpy()[test])}


def make_synthetic(n, seed, future_signal: bool):
    """Generate n transactions over days; burst followers have independent labels.

    Each row initially has a unique card. For the signal condition, the next
    three rows inherit a fraud row's card when possible, forming a short burst.
    The control draws its burst count and positions independently of labels. Burst
    followers have large amounts, giving the future neighborhood a signal.
    """
    rng = np.random.default_rng(seed)
    t = np.arange(n, dtype=float) * 1000
    y = (rng.random(n) < .05).astype(int)
    card = np.arange(n)
    if future_signal:
        # Signal: bursts start at fraud rows; non-fraud followers inherit the card.
        starts = np.flatnonzero(y)
        follow = lambda j: not y[j]
    else:
        # Control: burst count drawn independently (Binomial(n, .05)); starts and followers chosen independently of labels.
        starts = np.sort(rng.choice(n, size=min(int(rng.binomial(n, .05)), n), replace=False))
        follow = lambda j: True
    amounts = rng.gamma(2, 50, n)
    for i in starts:
        for j in range(i + 1, min(i + 4, n)):
            if follow(j):
                card[j] = card[i]
                amounts[j] = 1000.
    return pd.DataFrame({'TransactionID': np.arange(n), 'R_emaildomain': rng.integers(0, 1000, n), 'TransactionDT': t, 'TransactionAmt': amounts,
        'card1': card, 'DeviceInfo': rng.integers(0, 1000, n),
        'P_emaildomain': rng.integers(0, 1000, n), 'addr1': rng.integers(0, 1000, n), 'isFraud': y})
