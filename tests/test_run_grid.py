import importlib.util
import json
import sys
import tempfile
import unittest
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

    def test_label_and_unsafe(self):
        with self.assertRaises(ValueError): run_grid.run_one(self.df, entry(), self.cfg, 'numpy_logreg', {}, ['isFraud'])
        for rid in ('../x', '/abs', 'a/b', '..'): self.assertIsNone(run_grid.SAFE_ID.fullmatch(rid))
