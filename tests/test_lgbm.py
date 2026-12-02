import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile
import types
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fraud_a.lgbm import NativeLGBM

try:
    import lightgbm  # noqa: F401
    HAS_LIGHTGBM = True
except ImportError:
    HAS_LIGHTGBM = False


class TestNativeLGBM(unittest.TestCase):
    def test_stub(self):
        calls = {}
        def dataset(data, **kwargs):
            self.assertEqual(data.dtype, np.float32)
            return (data, kwargs)
        def early(rounds, **kwargs):
            calls['early'] = (rounds, kwargs)
            return 'callback'
        def train(params, training, **kwargs):
            calls.update(params=params, training=training, kwargs=kwargs)
            return types.SimpleNamespace(best_iteration=4, predict=lambda x, **kw: np.full(len(x), .25))
        stub = types.SimpleNamespace(Dataset=dataset, early_stopping=early, train=train, __version__='stub')
        with patch.dict(sys.modules, {'lightgbm': stub}):
            model = NativeLGBM({'n_estimators': 10, 'early_stopping_rounds': 3}, 7)
            model.fit([[1], [2]], [0, 1], [[3]], [1])
            np.testing.assert_array_equal(model.predict_proba([[0]]), [[.75, .25]])
        self.assertEqual(calls['early'], (3, {'verbose': False}))
        self.assertEqual(calls['kwargs']['num_boost_round'], 10)
        self.assertEqual(calls['kwargs']['callbacks'], ['callback'])
        self.assertEqual(calls['params']['objective'], 'binary')
        self.assertEqual(calls['params']['metric'], 'average_precision')
        self.assertTrue(calls['params']['deterministic'])
        self.assertEqual(calls['params']['num_threads'], min(8, os.cpu_count() or 1))
        for key in ('seed', 'bagging_seed', 'feature_fraction_seed', 'data_random_seed'):
            self.assertEqual(calls['params'][key], 7)
        self.assertEqual(model.best_iteration, 4)

    @unittest.skipUnless(HAS_LIGHTGBM, 'lightgbm is not installed')
    def test_real_deterministic(self):
        rng = np.random.default_rng(12)
        x = rng.normal(size=(200, 3))
        y = (x[:, 0] + x[:, 1] > 0).astype(int)
        predictions = []
        for _ in range(2):
            model = NativeLGBM({'n_estimators': 12, 'early_stopping_rounds': 3, 'num_threads': 1}, 3)
            model.fit(x[:150], y[:150], x[150:], y[150:])
            predictions.append(model.predict_proba(x[150:]))
        self.assertEqual(predictions[0].shape, (50, 2))
        np.testing.assert_allclose(predictions[0].sum(axis=1), 1)
        np.testing.assert_array_equal(*predictions)

    @unittest.skipUnless(HAS_LIGHTGBM, 'lightgbm is not installed')
    def test_partial_grid_end_to_end(self):
        spec = importlib.util.spec_from_file_location('run_grid_lgbm', ROOT / 'scripts/run_grid.py')
        runner = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(runner)
        grid = json.loads((ROOT / 'configs/grid_g2_frozen.json').read_text())
        grid['runs'] = [next(r for r in grid['runs'] if r['feature_set'] == 'raw')]
        grid['lightgbm_params'] = {'n_estimators': 10, 'early_stopping_rounds': 3}
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            path, out = Path(tmp) / 'grid.json', Path(tmp) / 'out'
            path.write_text(json.dumps(grid))
            with patch.object(sys, 'argv', ['run_grid', '--grid', str(path), '--synthetic', '300', '--backend', 'lightgbm', '--out', str(out)]):
                self.assertEqual(runner.main(), 0)
            self.assertEqual(json.loads((out / 'summary.json').read_text())['n_ok'], 1)
            metrics = json.loads((out / grid['runs'][0]['run_id'] / 'metrics.json').read_text())
            self.assertGreater(metrics['best_iteration'], 0)
            self.assertEqual(metrics['lightgbm_version'], lightgbm.__version__)
