import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('run_grid', ROOT / 'scripts/run_grid.py')
run_grid = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_grid)
from fraud_a.audit import make_synthetic
from fraud_a.config import load_config


def entry(mode, fs='single', rid=None):
    return {'run_id': rid or f'main__{fs}__{mode}__w1d__k1__s0', 'feature_set': fs, 'mode': mode,
            'keys': ['card1'], 'windows_s': [4000], 'seed': 0}


class TestRunGrid(unittest.TestCase):
    def setUp(self):
        self.cfg = load_config(ROOT / 'configs/experiment.toml')
        self.cfg['eval']['n_boot'] = 100
        self.df = make_synthetic(3000, 42, True)

    def test_pair_end_to_end(self):
        preds = {}
        for m in ('pit', 'future'):
            pred, res = run_grid.run_one(self.df, entry(m), self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])
            preds[entry(m)['run_id']] = pred
            self.assertEqual(len(pred['row']), res['n']['test'])
        runs = {entry(m)['run_id']: entry(m) for m in ('pit', 'future')}
        pairs = run_grid.paired_analysis(preds, runs, self.cfg)
        self.assertEqual(len(pairs), 1)
        p = pairs[0]
        f, q = preds[p['future']], preds[p['pit']]
        np.testing.assert_array_equal(f['row'], q['row'])
        self.assertEqual(p['n_blocks'], len(np.unique(f['block'])))
        self.assertGreater(p['ci'][0], 0)  # injected future leakage detected

    def test_label_rejected(self):
        with self.assertRaises(ValueError):
            run_grid.run_one(self.df, entry('pit'), self.cfg, 'numpy_logreg', {}, ['isFraud'])
        bad = entry('pit'); bad['keys'] = ['isFraud']
        with self.assertRaises(ValueError):
            run_grid.run_one(self.df, bad, self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])

    def test_unsafe_run_id(self):
        for rid in ('../x', '/abs', 'a/b', '..'):
            self.assertIsNone(run_grid.SAFE_ID.fullmatch(rid))
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / 'g.json'
            grid.write_text(json.dumps({'version': 't', 'frozen_at_g2': False, 'lightgbm_params': {},
                                        'runs': [entry('pit', rid='../escape')]}))
            out = Path(d) / 'out'
            sys.argv = ['run_grid', '--backend', 'numpy_logreg', '--synthetic', '300', '--grid', str(grid), '--out', str(out), '--pred-dir', str(Path(d) / 'pred')]
            self.assertEqual(run_grid.main(), 1)
            self.assertFalse((Path(d) / 'escape').exists())
            self.assertEqual(json.loads((out / 'summary.json').read_text())['failures'][0]['run_id'], '../escape')


    def test_structured_pairing(self):
        # Mismatched settings must not pair even if ids look alike; seed comes from metadata.
        a = entry('pit', rid='x_pit'); b = entry('future', rid='x_future'); b['windows_s'] = [8000]
        c = entry('future', rid='odd-id'); c['seed'] = 0
        preds = {}
        for r in (a, b, c):
            preds[r['run_id']], _ = run_grid.run_one(self.df, r, self.cfg, 'numpy_logreg', {}, ['TransactionAmt'])
        pairs = run_grid.paired_analysis(preds, {r['run_id']: r for r in (a, b, c)}, self.cfg)
        self.assertEqual([(p['future'], p['pit']) for p in pairs], [('odd-id', 'x_pit')])

    def test_duplicate_ids_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            grid = Path(d) / 'g.json'
            grid.write_text(json.dumps({'version': 't', 'frozen_at_g2': False, 'lightgbm_params': {},
                                        'runs': [entry('pit'), entry('pit')]}))
            sys.argv = ['run_grid', '--backend', 'numpy_logreg', '--synthetic', '300', '--grid', str(grid),
                        '--out', str(Path(d) / 'out'), '--pred-dir', str(Path(d) / 'pred')]
            with self.assertRaises(SystemExit):
                run_grid.main()
            self.assertFalse((Path(d) / 'out').exists())

    def test_label_alias_config_rejected(self):
        import tomllib, fraud_a.config as c
        raw = (ROOT / 'configs/experiment.toml').read_text().replace('amount_col = "TransactionAmt"', 'amount_col = "isFraud"')
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / 'c.toml'; p.write_text(raw)
            with self.assertRaises(ValueError):
                c.load_config(p)


if __name__ == '__main__':
    unittest.main()
