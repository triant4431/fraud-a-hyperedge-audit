"""Small native LightGBM adapter without the optional sklearn dependency."""
import os

import numpy as np

from .grid import FROZEN_LIGHTGBM_PARAMS

LIGHTGBM_PARAM_KEYS = frozenset(FROZEN_LIGHTGBM_PARAMS)


def merged_params(params):
    if not isinstance(params, dict):
        raise ValueError('lightgbm_params must be an object')
    unknown = set(params) - LIGHTGBM_PARAM_KEYS
    if unknown:
        raise ValueError(f'unknown lightgbm_params: {sorted(unknown)}')
    return {**FROZEN_LIGHTGBM_PARAMS, **params}


class NativeLGBM:
    def __init__(self, params, seed):
        self.params = merged_params(params)
        self.seed = seed
        self.best_iteration = None

    def fit(self, X_train, y_train, X_valid, y_valid):
        import lightgbm as lgb
        p = self.params
        threads = min(int(p['num_threads']), os.cpu_count() or 1)
        train_params = {key: p[key] for key in ('objective', 'learning_rate', 'num_leaves')}
        train_params.update(metric='average_precision', deterministic=True, num_threads=threads,
                            verbosity=-1, seed=self.seed, bagging_seed=self.seed,
                            feature_fraction_seed=self.seed, data_random_seed=self.seed)
        train = lgb.Dataset(np.asarray(X_train, dtype=np.float32), label=y_train)
        valid = lgb.Dataset(np.asarray(X_valid, dtype=np.float32), label=y_valid, reference=train)
        self.model = lgb.train(train_params, train, num_boost_round=p['n_estimators'],
                               valid_sets=[valid],
                               callbacks=[lgb.early_stopping(p['early_stopping_rounds'], verbose=False)])
        self.best_iteration = self.model.best_iteration
        self.lightgbm_version = lgb.__version__
        return self

    def predict_proba(self, X):
        probabilities = np.asarray(self.model.predict(np.asarray(X, dtype=np.float32),
                                                      num_iteration=self.best_iteration))
        return np.column_stack((1 - probabilities, probabilities))

    def gain_importance(self):
        """Gain in input feature order at the selected iteration."""
        return self.model.feature_importance(importance_type="gain", iteration=self.best_iteration)
