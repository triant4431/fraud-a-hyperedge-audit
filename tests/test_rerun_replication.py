import importlib.util
import json
import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'scripts'))
from rerun_replication import run_frame, compare_determinism
from freeze_run import freeze, FROZEN
from fraud_a.audit import make_synthetic
from fraud_a.config import load_config


class TestReplicationDriver(unittest.TestCase):
    def test_wiring_and_comparator(self):
        grid = json.loads((ROOT / 'configs/grid_g2_frozen.json').read_text())
        run = next(r for r in grid['runs'] if r['group'] == 'replication' and r['feature_set'] == 'raw')
        df = make_synthetic(300, 42, True)
        cfg = load_config(ROOT / 'configs/experiment.toml')
        pred, result, diag = run_frame(df, float(df.TransactionDT.max()), run, cfg, {}, backend='numpy_logreg')
        self.assertEqual(len(diag['valid_y']), result['n']['valid'])
        self.assertEqual(len(diag['test_y']), result['n']['test'])
        self.assertEqual(result['classification']['all']['valid_f1']['tp'] + result['classification']['all']['valid_f1']['fn'], result['n']['test_pos'])
        # The default call retains the original two-item payload and predictions.
        from run_grid import run_one
        default_pred, default_result = run_one(df, run, cfg, 'numpy_logreg', {}, ['TransactionAmt'], float(df.TransactionDT.max()))
        for key in pred:
            np.testing.assert_array_equal(default_pred[key], pred[key])
        self.assertEqual(default_result['test_all'], result['test_all'])
        result['best_iteration'] = 1
        self.assertEqual(compare_determinism(pred, result, pred, result)['status'], 'PASS')
        altered = dict(pred, score=pred['score'] + 1e-5)
        self.assertEqual(compare_determinism(altered, result, pred, result)['status'], 'FAIL')

    def test_refuses_protected_paths(self):
        for path in (ROOT, ROOT / 'anything', FROZEN, FROZEN / 'out'):
            with self.assertRaises(ValueError): freeze(path)

class TestReviewRegressions(unittest.TestCase):
    def setUp(self):
        import tempfile
        from unittest.mock import patch
        self.patch = patch
        Path('/tmp/f1fpr-smoke').mkdir(exist_ok=True)
        self.tmp = tempfile.TemporaryDirectory(dir='/tmp/f1fpr-smoke')
        self.base = Path(self.tmp.name)
        grid = json.loads((ROOT / 'configs/grid_g2_frozen.json').read_text())
        self.run = next(r for r in grid['runs'] if r['group'] == 'replication' and r['feature_set'] == 'raw' and r['seed'] == 0)
        self.frozen = self.base / 'frozen'
        self.frozen.mkdir()
        import shutil
        for name in ('grid_g2_frozen.json', 'experiment.toml'):
            shutil.copyfile(ROOT / 'configs' / name, self.frozen / name)
        df = make_synthetic(300, 42, True)
        self.pred, self.result, self.diag = run_frame(df, float(df.TransactionDT.max()), self.run, load_config(ROOT / 'configs/experiment.toml'), {}, backend='numpy_logreg')
        self.result['best_iteration'] = 1
        self.rid = self.run['run_id']
        (self.frozen / 'out' / self.rid).mkdir(parents=True)
        (self.frozen / 'out' / self.rid / 'metrics.json').write_text(json.dumps(self.result))
        (self.base / 'frozen.local_predictions').mkdir()
        np.savez(self.base / 'frozen.local_predictions' / (self.rid + '.npz'), **self.pred)

    def tearDown(self):
        self.tmp.cleanup()

    def test_comparator_metadata_and_undefined(self):
        import copy
        for key in ('train', 'valid', 'test', 'test_pos'):
            other = copy.deepcopy(self.result); other['n'][key] += 1
            self.assertEqual(compare_determinism(self.pred, self.result, self.pred, other)['status'], 'FAIL')
        for key in ('n_complete_test_rows', 'n_features', 'feature_cols'):
            other = copy.deepcopy(self.result)
            other[key] = other[key] + (['extra'] if key == 'feature_cols' else 1)
            self.assertEqual(compare_determinism(self.pred, self.result, self.pred, other)['status'], 'FAIL')
        a = copy.deepcopy(self.result); b = copy.deepcopy(self.result)
        a['test_all']['ap'] = float('nan'); b['test_all']['ap'] = None
        self.assertEqual(compare_determinism(self.pred, a, self.pred, b)['status'], 'PASS')
        del b['n']['valid']
        with self.assertRaises(KeyError): compare_determinism(self.pred, a, self.pred, b)

    def test_preflight_and_provenance(self):
        import rerun_replication as driver
        args = ['--run-dir', str(self.base / 'out'), '--frozen-run-dir', str(self.frozen), '--arms', 'raw', '--seeds', '0']
        (self.frozen / 'out' / self.rid / 'metrics.json').unlink()
        with self.patch.object(driver.data, 'load_ieee') as load:
            with self.assertRaises(FileNotFoundError): driver.main(args)
            load.assert_not_called()
        (self.frozen / 'experiment.toml').write_text('different')
        with self.assertRaisesRegex(ValueError, 'differs'): driver.main(args)
        self.assertFalse((self.base / 'out').exists())

    def test_driver_failure_and_artifact_order(self):
        import rerun_replication as driver
        args = ['--run-dir', str(self.base / 'out'), '--frozen-run-dir', str(self.frozen), '--arms', 'raw', '--seeds', '0']
        changed = dict(self.pred, score=self.pred['score'] + 0.01)
        with self.patch.object(driver.data, 'load_ieee', return_value=(None, 1)), self.patch.object(driver, 'run_frame', return_value=(changed, self.result, self.diag)), self.patch.object(driver, 'sha', wraps=driver.sha):
            self.assertEqual(driver.main(args), 1)
        dest = self.base / 'out'
        self.assertEqual(json.loads((dest / 'determinism.json').read_text())[self.rid]['status'], 'FAIL')
        self.assertEqual(json.loads((dest / 'events.jsonl').read_text().splitlines()[-1])['determinism']['status'], 'FAIL')
        self.assertTrue((dest / 'out' / self.rid / 'metrics.json').exists())
        self.assertTrue((dest / 'arrays' / (self.rid + '.npz')).exists())
        self.assertIn('experiment', json.loads((dest / 'manifest.json').read_text())['config_sha256'])

    def test_freeze_rejects_links_and_unsafe_names(self):
        import os
        for kind in ('hard', 'symlink', 'newline', 'backslash'):
            directory = self.base / kind; directory.mkdir()
            outside = self.base / (kind + '_outside'); outside.write_text('x')
            if kind == 'hard': os.link(outside, directory / 'file')
            elif kind == 'symlink': (directory / 'file').symlink_to(outside)
            else: (directory / ('bad\nname' if kind == 'newline' else 'bad\\name')).write_text('x')
            before = outside.stat().st_mode
            with self.assertRaises(ValueError): freeze(directory)
            self.assertEqual(outside.stat().st_mode, before)
            self.assertFalse((directory / 'SHA256SUMS').exists())

    def test_freeze_verifies_written_manifest(self):
        import subprocess
        directory = self.base / 'verify'; directory.mkdir()
        (directory / 'file with spaces').write_text('hello')
        freeze(directory)
        subprocess.run(['sha256sum', '-c', 'SHA256SUMS'], cwd=directory, check=True, capture_output=True)
        directory.chmod(0o755)
        for p in directory.iterdir(): p.chmod(0o644)

    def test_memory_current_and_peak(self):
        import io
        import rerun_replication as driver
        from types import SimpleNamespace
        def fake_open(path, *args, **kwargs):
            return io.StringIO('VmRSS: 1024 kB\n' if path == '/proc/self/status' else 'MemAvailable: 2048 kB\n')
        with self.patch('builtins.open', side_effect=fake_open), self.patch.object(driver.resource, 'getrusage', return_value=SimpleNamespace(ru_maxrss=102400)):
            self.assertEqual(driver.memory(), {'rss_mb': 1.0, 'peak_rss_mb': 100.0, 'mem_available_mb': 2.0})

    def test_comparison_error_preserves_artifacts(self):
        import rerun_replication as driver
        args = ['--run-dir', str(self.base / 'out'), '--frozen-run-dir', str(self.frozen), '--arms', 'raw', '--seeds', '0']
        with self.patch.object(driver.data, 'load_ieee', return_value=(None, 1)), self.patch.object(driver, 'run_frame', return_value=(self.pred, self.result, self.diag)), self.patch.object(driver, 'compare_determinism', side_effect=ValueError('comparison failed')):
            self.assertEqual(driver.main(args), 1)
        dest = self.base / 'out'
        self.assertTrue((dest / 'out' / self.rid / 'metrics.json').exists())
        self.assertTrue((dest / 'arrays' / (self.rid + '.npz')).exists())
        self.assertEqual(json.loads((dest / 'determinism.json').read_text())[self.rid]['status'], 'FAIL')
        self.assertEqual(json.loads((dest / 'events.jsonl').read_text().splitlines()[-1])['kind'], 'run_fail')

    def test_archive_write_failure_does_not_publish(self):
        import rerun_replication as driver
        args = ['--run-dir', str(self.base / 'out'), '--frozen-run-dir', str(self.frozen), '--arms', 'raw', '--seeds', '0']
        with self.patch.object(driver.data, 'load_ieee', return_value=(None, 1)), self.patch.object(driver, 'run_frame', return_value=(self.pred, self.result, self.diag)), self.patch.object(driver.np, 'savez', side_effect=OSError('disk full')):
            self.assertEqual(driver.main(args), 1)
        dest = self.base / 'out'
        self.assertFalse((dest / 'arrays' / (self.rid + '.npz')).exists())
        self.assertFalse((dest / 'out' / self.rid / 'metrics.json').exists())
        self.assertEqual(json.loads((dest / 'determinism.json').read_text()), {})

    def test_freeze_detects_corrupted_written_manifest(self):
        directory = self.base / 'corrupt'; directory.mkdir()
        (directory / 'file').write_text('hello')
        original = Path.write_text
        def corrupt(path, text, *args, **kwargs):
            if path.name == 'SHA256SUMS': text = '0' * 64 + '  file\n'
            return original(path, text, *args, **kwargs)
        with self.patch.object(Path, 'write_text', corrupt):
            with self.assertRaisesRegex(ValueError, 'checksum verification'): freeze(directory)
        self.assertTrue((directory / 'file').stat().st_mode & 0o200)
