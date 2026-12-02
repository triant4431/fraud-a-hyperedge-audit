import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fraud_a.grid import apply_cuts, validate_grid, FROZEN_LIGHTGBM_PARAMS


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = ROOT / 'configs/grid_g2_frozen.json'
        cls.grid = json.loads(cls.path.read_text())

    def test_current_file_and_cuts(self):
        self.assertEqual(self.grid['lightgbm_params'], FROZEN_LIGHTGBM_PARAMS)
        self.assertEqual(validate_grid(self.grid), [])
        self.assertEqual([len(apply_cuts(self.grid, n)) for n in range(4)], [91, 76, 74, 68])

    def test_mutations_are_rejected(self):
        def protected(g):
            run = next(r for r in g['runs'] if r['group'] == 'per_key' and r['keys'] == ['card1'] and r['seed'] == 0)
            g['cut_order'][0]['remove'][0] = run['run_id']
        mutations = {
            'drop run': lambda g: g['runs'].pop(),
            'duplicate id': lambda g: g['runs'][1].update(run_id=g['runs'][0]['run_id']),
            'replication key in main': lambda g: g['runs'][1]['keys'].append('R_emaildomain'),
            'window': lambda g: g['runs'][1].update(windows_s=[123]),
            'seed': lambda g: g['runs'][1].update(seed=9),
            'frozen': lambda g: g.update(frozen_at_g2=False),
            'hash': lambda g: g.update(runs_sha256='0' * 64),
            'extra model parameter': lambda g: g['lightgbm_params'].update(random_state=99),
            'missing model parameter': lambda g: g['lightgbm_params'].pop('objective'),
            'stage size': lambda g: g['cut_order'][0].update(n_runs_after=75),
            'unknown cut': lambda g: g['cut_order'][0]['remove'].append('unknown'),
            'protected cut': protected,
        }
        for name, mutate in mutations.items():
            with self.subTest(name=name):
                grid = copy.deepcopy(self.grid)
                mutate(grid)
                self.assertTrue(validate_grid(grid))

    def test_malformed_types(self):
        import hashlib
        mutations = [lambda g: next(r for r in g['runs'] if r['cap'])['cap'].update(per_relation=10.0),
                     lambda g: g.update(lightgbm_params=None), lambda g: g['runs'][0].update(group=[]),
                     lambda g: g['runs'][1].update(windows_s=[86400.0]),
                     lambda g: g['runs'][0].update(seed=True), lambda g: g['runs'][0].update(keys='card1'),
                     lambda g: g['runs'].__setitem__(0, []), lambda g: g.update(runs={}),
                     lambda g: g.update(cut_order=None)]
        for mutate in mutations:
            g = copy.deepcopy(self.grid)
            mutate(g)
            g['runs_sha256'] = hashlib.sha256(json.dumps(g['runs'], sort_keys=True, separators=(',', ':')).encode()).hexdigest()
            with self.subTest(mutation=mutate): self.assertTrue(validate_grid(g))

    def test_generator_determinism_and_overwrite_guard(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'grid.json'
            command = [sys.executable, str(ROOT / 'scripts/make_grid.py'), str(path)]
            subprocess.run(command, check=True, capture_output=True)
            first = path.read_bytes()
            subprocess.run(command, check=True, capture_output=True)
            self.assertEqual(first, path.read_bytes())
            self.assertEqual(first, self.path.read_bytes())
        result = subprocess.run([sys.executable, str(ROOT / 'scripts/make_grid.py')], capture_output=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b'--force-overwrite-frozen', result.stderr)

    def test_cli_reports_all_violations(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'bad.json'
            grid = copy.deepcopy(self.grid)
            grid['frozen_at_g2'] = False
            grid['runs_sha256'] = 'wrong'
            path.write_text(json.dumps(grid))
            result = subprocess.run([sys.executable, str(ROOT / 'scripts/validate_grid.py'), str(path)], capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            self.assertIn('frozen_at_g2', result.stderr)
            self.assertIn('runs_sha256', result.stderr)


if __name__ == '__main__':
    unittest.main()
