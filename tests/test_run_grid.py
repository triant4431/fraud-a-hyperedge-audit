import importlib.util
import json
import sys
import tempfile
import unittest
import types
from pathlib import Path
from unittest.mock import patch
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('run_grid', ROOT / 'scripts/run_grid.py')
run_grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_grid)
from fraud_a.audit import make_synthetic
from fraud_a.config import load_config


def entry(mode='pit', key='card1', group='per_key', feature='single'):
    return {'run_id': f'{group}-{key}-{mode}', 'group': group, 'scheme': 'replication' if group == 'replication' else 'main', 'model': 'lightgbm', 'feature_set': feature, 'mode': mode, 'keys': [] if feature == 'raw' else [key], 'windows_s': [] if feature == 'raw' else [4000], 'seed': 0, 'cap': {'per_relation': 10, 'total': 50} if feature == 'replication_union' else None}


class TestRunGrid(unittest.TestCase):
    def test_model_allowlist_and_longdouble(self):
        params = json.loads((ROOT / 'configs/grid_g2_frozen.json').read_text())['lightgbm_params']
        params['random_state'] = 99
        with self.assertRaisesRegex(ValueError, 'random_state'):
            run_grid.make_model('lightgbm', 7, params)
        model = run_grid.make_model('lightgbm', 7, {'n_estimators': 10})
        self.assertEqual(model.seed, 7)
        self.assertEqual(model.params['objective'], 'binary')
        self.assertEqual(run_grid.json_safe(np.longdouble('1.5')), 1.5)
        self.assertEqual(run_grid.json_safe(np.array([1.5, np.inf], dtype=np.longdouble)), [1.5, None])
        grid = json.loads((ROOT / 'configs/grid_g2_frozen.json').read_text())
        grid['lightgbm_params'] = params
        self.assertTrue(run_grid.grid_module.validate_grid(grid))
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            path = Path(tmp) / 'bad.json'
            path.write_text(json.dumps(grid))
            with patch.object(sys, 'argv', ['run_grid', '--grid', str(path), '--dry-run']):
                with self.assertRaises(SystemExit): run_grid.main()
            with patch.object(sys, 'argv', ['run_grid', '--grid', str(path), '--synthetic', '300', '--backend', 'lightgbm', '--out', str(Path(tmp) / 'out')]):
                with self.assertRaisesRegex(SystemExit, 'unknown lightgbm_params.*random_state'):
                    run_grid.main()

    def setUp(self):
        self.cfg = load_config(ROOT / 'configs/experiment.toml')
        self.cfg['eval']['n_boot'] = 20
        self.df = make_synthetic(300, 42, True)

    def test_splits_and_complete_metrics(self):
        for group, sizes in [('main', (180, 60, 60)), ('replication', (210, 45, 45))]:
            r = entry(group=group, feature='raw', mode='none')
            pred, res = run_grid.run_one(self.df, r, self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])
            self.assertEqual(tuple(res['n'][k] for k in ('train', 'valid', 'test')), sizes)
            self.assertEqual(res['n_complete_test_rows'], sizes[2])
            self.assertIn('time', pred)
        r = entry()
        _, res = run_grid.run_one(self.df, r, self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])
        self.assertLess(res['n_complete_test_rows'], res['n']['test'])
        self.assertNotEqual(res['test_all']['n_neg'], res['test_complete']['n_neg'])

    def test_replication(self):
        _, res = run_grid.run_one(self.df, entry(group='replication', feature='replication_union'), self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])
        self.assertGreater(res['n_features'], 1)

    def test_pairs_contrasts_and_missing(self):
        runs = [entry(m, k) for k in ('card1', 'DeviceInfo', 'addr1') for m in ('pit', 'pf', 'fo')]
        preds = {r['run_id']: run_grid.run_one(self.df, r, self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])[0] for r in runs}
        analysis = run_grid.paired_analysis(preds, {r['run_id']: r for r in runs}, self.cfg, self.df.TransactionDT.max())
        self.assertEqual([p['kind'] for p in analysis['pairs']].count('L'), 3)
        self.assertEqual([p['kind'] for p in analysis['pairs']].count('A'), 3)
        c = analysis['contrasts']
        self.assertEqual(c[0]['alpha'], .05)
        self.assertEqual(c[1]['alpha'], .0125)
        self.assertEqual(c[0]['status'], 'ok')
        self.assertTrue(any(x['status'] == 'missing_inputs' for x in c))
        bad = dict(preds); bad[runs[0]['run_id']] = dict(bad[runs[0]['run_id']], row=np.arange(60))
        with self.assertRaises(ValueError): run_grid.paired_analysis(bad, {r['run_id']: r for r in runs}, self.cfg)

    def test_nan_ci(self):
        runs = [entry('pit'), entry('pf')]
        preds = {r['run_id']: run_grid.run_one(self.df, r, self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])[0] for r in runs}
        for p in preds.values(): p['y'][:] = 0
        pair = run_grid.paired_analysis(preds, {r['run_id']: r for r in runs}, self.cfg)['pairs'][0]
        self.assertEqual(pair['complete']['decision'], 'inconclusive')
        self.assertTrue(pair['complete']['ci_unavailable'])

    def test_dry_run_and_real_path_refusal(self):
        with patch.object(sys, 'argv', ['run_grid', '--dry-run']): self.assertEqual(run_grid.main(), 0)
        with patch.object(sys, 'argv', ['run_grid', '--data', '/tmp/nonexistent.csv', '--backend', 'numpy_logreg', '--out', str(ROOT / 'forbidden')]):
            with self.assertRaises(SystemExit): run_grid.main()
        with patch.object(sys, 'argv', ['run_grid', '--data', '/tmp/nonexistent.csv', '--backend', 'numpy_logreg', '--out', '/tmp/outside', '--pred-dir', str(ROOT / 'forbidden')]):
            with self.assertRaises(SystemExit): run_grid.main()

    def test_cold_start_available(self):
        import pandas as pd
        df = pd.DataFrame({'card1': [1, 1, 2, 1], 'addr1': [1, 1, 2, 1], 'TransactionDT': [0, 10, 20, 30]})
        cfg = dict(self.cfg, cold_start={'key': 'card1+addr1', 'k': 0, 'warmup_seconds': 0})
        raw = entry(mode='none', group='main', feature='raw')
        aug = entry(mode='pit', group='main')
        aug['windows_s'] = [86400]
        shared = {'row': np.array([2, 3]), 'y': np.array([1, 1]), 'block': np.array([0, 0]), 'time': np.array([20, 30]), 'threshold': .5}
        preds = {raw['run_id']: dict(shared, score=np.array([0., 0.])), aug['run_id']: dict(shared, score=np.array([1., 0.]))}
        result = run_grid.cold_start_analysis(df, preds, {r['run_id']: r for r in (raw, aug)}, cfg)[0]
        self.assertFalse(result['unavailable'])
        self.assertEqual(result['did'], 1.)
        self.assertEqual(result['ci'], (1., 1.))

    def test_main_grid_output_and_unavailable_strict_json(self):
        frozen = json.loads((ROOT / 'configs/grid_g2_frozen.json').read_text())
        frozen['runs'] = [r for r in frozen['runs'] if r['group'] == 'main' and r['seed'] == 0 and (r['feature_set'] == 'raw' or (r['feature_set'] in ('single', 'multikey') and r['mode'] == 'pit'))]
        def reject_constant(value):
            raise ValueError(value)
        with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
            path = Path(tmp) / 'grid.json'
            path.write_text(json.dumps(frozen))
            out = Path(tmp) / 'out'
            with patch.object(sys, 'argv', ['run_grid', '--grid', str(path), '--synthetic', '300', '--backend', 'numpy_logreg', '--out', str(out)]):
                self.assertEqual(run_grid.main(), 0)
            summary = json.loads((out / 'summary.json').read_text(), parse_constant=reject_constant)
            self.assertEqual({r['feature_set'] for r in summary['h_a2']}, {'single', 'multikey'})
            for r in frozen['runs']:
                json.loads((out / r['run_id'] / 'metrics.json').read_text(), parse_constant=reject_constant)
            record = summary['h_a2'][0]
            self.assertTrue(record['unavailable'])
            self.assertIn('no positives', record['reason'])
            self.assertIsNone(record['did'])
            self.assertEqual(summary['rows'][1]['n_complete_test_rows'], 0)
            self.assertIsNone(summary['rows'][1]['test_complete']['recall'])

    def test_label_and_unsafe(self):
        with self.assertRaises(ValueError): run_grid.run_one(self.df, entry(), self.cfg, 'numpy_logreg', {}, ['isFraud'])
        for rid in ('../x', '/abs', 'a/b', '..'): self.assertIsNone(run_grid.SAFE_ID.fullmatch(rid))
