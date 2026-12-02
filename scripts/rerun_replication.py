"""Reproduce the frozen replication arms and retain local validation diagnostics."""
from __future__ import annotations
import argparse
import hashlib
import json
import os
import platform
import resource
import signal
import subprocess
import sys
import time
import traceback
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import lightgbm

from run_grid import ROOT, SAFE_ID, json_safe, run_one
from fraud_a import data, evaluate, keys
from fraud_a.config import load_config
from fraud_a.lgbm import merged_params

IEEE = Path('/workspace/research/hyperedge/data/raw/ieee-fraud-detection')
FROZEN = Path('/workspace/research/hyperedge/runs/g2-91-lgbm-20261202')
KST = timezone(timedelta(hours=9))


def now():
    return datetime.now(KST).isoformat(timespec='seconds')


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def write_json(path, obj):
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(json_safe(obj), indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def memory():
    with open('/proc/self/status') as f:
        rss = next(int(line.split()[1]) / 1024 for line in f if line.startswith('VmRSS:'))
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    with open('/proc/meminfo') as f:
        available = next(int(line.split()[1]) / 1024 for line in f if line.startswith('MemAvailable:'))
    return {'rss_mb': round(rss, 1), 'peak_rss_mb': round(peak, 1), 'mem_available_mb': round(available, 1)}


def compare_determinism(pred, result, frozen_pred, frozen_result):
    """Compare the original two scopes, including undefined floating metrics."""
    exact = {k: bool(np.array_equal(pred[k], frozen_pred[k])) for k in ('row', 'y', 'time', 'block')}
    for key in ('train', 'valid', 'test', 'test_pos'):
        exact[f'n.{key}'] = result['n'][key] == frozen_result['n'][key]
    for key in ('n_complete_test_rows', 'n_features', 'feature_cols'):
        exact[key] = result[key] == frozen_result[key]
    exact['best_iteration'] = result['best_iteration'] == frozen_result['best_iteration']
    exact['flag_mask'] = bool(np.array_equal(pred['score'] >= float(pred['threshold']), frozen_pred['score'] >= float(frozen_pred['threshold'])))
    for scope in ('test_all', 'test_complete'):
        for key in ('n_pos', 'n_neg', 'n_flagged'):
            exact[f'{scope}.{key}'] = result[scope][key] == frozen_result[scope][key]
    for scope in ('test_all', 'test_complete'):
        def counts(p, metadata):
            mask = (np.ones(len(p['y']), dtype=bool) if scope == 'test_all' else
                    keys.complete_window_mask(p['time'], max(metadata['run']['windows_s'], default=0), metadata['file_end']))
            y = p['y'][mask]; flag = p['score'][mask] >= float(p['threshold'])
            return tuple(int(np.sum(x)) for x in (flag & (y == 1), flag & (y == 0), ~flag & (y == 1), ~flag & (y == 0)))
        exact[f'{scope}.confusion_counts'] = counts(pred, result) == counts(frozen_pred, frozen_result)
    def difference(a, b):
        a = float('nan') if a is None else float(a)
        b = float('nan') if b is None else float(b)
        if np.isnan(a) or np.isnan(b):
            return 0.0 if np.isnan(a) and np.isnan(b) else float('inf')
        if a == b:
            return 0.0
        return abs(a - b)
    scores = np.asarray(pred['score']); frozen_scores = np.asarray(frozen_pred['score'])
    score_diff = float(np.max(np.abs(scores - frozen_scores))) if scores.shape == frozen_scores.shape and scores.size else (0.0 if scores.shape == frozen_scores.shape else float('inf'))
    diffs = {'score': score_diff, 'threshold': max(difference(pred['threshold'], frozen_pred['threshold']), difference(result['threshold_valid_fpr'], frozen_result['threshold_valid_fpr']))}
    for scope in ('test_all', 'test_complete'):
        for key in ('recall', 'fpr', 'ap'):
            diffs[f'{scope}.{key}'] = difference(result[scope][key], frozen_result[scope][key])
    return {'status': 'PASS' if all(exact.values()) and all(v <= 1e-12 for v in diffs.values()) else 'FAIL', 'exact': exact, 'max_abs_diff': diffs}


def run_frame(df, file_end, run, cfg, params, backend='lightgbm'):
    pred, result, diag = run_one(df, run, cfg, backend, params, ['TransactionAmt'], file_end, return_diagnostics=True)
    f1_threshold = evaluate.threshold_at_f1(diag['valid_y'], diag['valid_score'])
    result['n']['valid_pos'] = int(diag['valid_y'].sum())
    result['threshold_valid_f1'] = f1_threshold
    result['threshold_valid_f1_degenerate'] = not bool(diag['valid_y'].sum())
    gain = diag['gain_importance']
    result['gain_top_features'] = [{'feature': str(diag['feature_cols'][i]), 'gain': float(gain[i])} for i in np.argsort(-gain, kind='stable')[:8]]
    result['diagnostic_feature_cols'] = diag['diagnostic_feature_cols'].tolist()
    result['classification'] = {}
    for scope, mask in [('all', np.ones(len(pred['y']), dtype=bool)), ('complete', diag['test_complete'])]:
        result['classification'][scope] = {}
        for label, threshold in [('valid_f1', f1_threshold), ('valid_fpr', float(pred['threshold']))]:
            result['classification'][scope][label] = evaluate.classification_at_threshold(pred['y'][mask], pred['score'][mask], threshold) if mask.any() else None
    return pred, result, diag


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--arms', default='raw,pit,pf')
    ap.add_argument('--frozen-run-dir', default=str(FROZEN))
    ap.add_argument('--smoke-rows', type=int)
    a = ap.parse_args(argv)
    dest = Path(a.run_dir).resolve()
    if any(dest == p or dest.is_relative_to(p) or p.is_relative_to(dest) for p in (ROOT, FROZEN, FROZEN.with_name(FROZEN.name + '.local_predictions'), IEEE.parent.parent)):
        ap.error('run-dir must be outside the repo and immutable data/run directories')
    seeds = [int(x) for x in a.seeds.split(',')]
    arms = a.arms.split(',')
    if not arms or set(arms) - {'raw', 'pit', 'pf'} or len(set(arms)) != len(arms) or len(set(seeds)) != len(seeds) or set(seeds) - set(range(5)):
        ap.error('invalid or duplicate arms/seeds')
    grid_path = ROOT / 'configs/grid_g2_frozen.json'
    grid = json.loads(grid_path.read_text()); params = merged_params(grid['lightgbm_params'])
    config_path = ROOT / 'configs/experiment.toml'
    frozen_dir = Path(a.frozen_run_dir)
    provenance = {}
    for name, repo_path, frozen_path in (('grid', grid_path, frozen_dir / 'grid_g2_frozen.json'), ('experiment', config_path, frozen_dir / 'experiment.toml')):
        provenance[name] = {'repo': sha(repo_path), 'frozen': sha(frozen_path)}
        if provenance[name]['repo'] != provenance[name]['frozen']:
            raise ValueError(f'{name} differs from frozen copy')
    cfg = load_config(config_path)
    planned = [r for seed in seeds for arm in ('raw', 'pit', 'pf') if arm in arms for r in grid['runs'] if r['group'] == 'replication' and r['seed'] == seed and (('raw' if r['feature_set'] == 'raw' else r['mode']) == arm)]
    if len(planned) != len(seeds) * len(arms):
        raise ValueError('replication grid missing or duplicates arms')
    for run in planned:
        rid = run['run_id']
        if not SAFE_ID.fullmatch(rid): raise ValueError('unsafe run ID')
        json.loads((frozen_dir / 'out' / rid / 'metrics.json').read_text())
        with np.load(frozen_dir.with_name(frozen_dir.name + '.local_predictions') / (rid + '.npz'), allow_pickle=False) as archive:
            for key in archive.files: archive[key]
    dest.mkdir(parents=True, exist_ok=False)
    (dest / 'out').mkdir(); (dest / 'arrays').mkdir()
    manifest = {'config_sha256': provenance, 'start_kst': now(), 'code_revision': subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip(), 'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'lightgbm': lightgbm.__version__, 'effective_threads': min(int(params['num_threads']), os.cpu_count() or 1), 'input_sha256': {name: sha(IEEE / name) for name in ('train_transaction.csv', 'train_identity.csv')}, 'grid_sha256': sha(grid_path), 'smoke_rows': a.smoke_rows, 'feature_order_by_run': {}, 'split_boundaries': None}
    write_json(dest / 'manifest.json', manifest)
    df, file_end = data.load_ieee(IEEE, a.smoke_rows)
    failures, checks = [], {}
    def event(kind, **kw):
        rec = {'ts': now(), 'kind': kind, **memory(), **kw}
        with (dest / 'events.jsonl').open('a') as f: f.write(json.dumps(rec) + '\n')
        print(json.dumps(rec), flush=True)
    def heartbeat(rid, start):
        write_json(dest / 'heartbeat.json', {'ts': now(), 'run_id': rid, 'elapsed_s': time.time() - start if start else None, 'n_done': len(checks), 'n_fail': len(failures), 'n_planned': len(planned), **memory()})
    start = None; rid = None
    def guard(signum, frame):
        mem = memory(); heartbeat(rid, start)
        if mem['rss_mb'] > 5120 or mem['mem_available_mb'] < 600 or time.time() - start > 900:
            raise TimeoutError(f'run resource guard: {mem}')
    signal.signal(signal.SIGALRM, guard)
    for run in planned:
        rid = run['run_id']; start = time.time()
        heartbeat(rid, start); event('run_start', run_id=rid, seconds=0)
        try:
            if not SAFE_ID.fullmatch(rid): raise ValueError('unsafe run ID')
            guard(None, None); signal.setitimer(signal.ITIMER_REAL, 5, 5)
            pred, result, diag = run_frame(df, file_end, run, cfg, grid['lightgbm_params'])
            signal.setitimer(signal.ITIMER_REAL, 0)
            result['run_seconds'] = round(time.time() - start, 3)
            out = dest / 'out' / rid; out.mkdir()
            arrays = {k: v for k, v in diag.items() if k not in ('best_iteration', 't1', 't2')}
            archive_path = dest / 'arrays' / (rid + '.npz')
            tmp = archive_path.with_name(archive_path.name + '.tmp')
            try:
                with tmp.open('wb') as f: np.savez(f, **arrays)
                os.replace(tmp, archive_path)
            finally:
                tmp.unlink(missing_ok=True)
            write_json(out / 'metrics.json', result)
            try:
                with np.load(frozen_dir.with_name(frozen_dir.name + '.local_predictions') / (rid + '.npz'), allow_pickle=False) as f:
                    check = compare_determinism(pred, result, f, json.loads((frozen_dir / 'out' / rid / 'metrics.json').read_text()))
            except Exception:
                checks[rid] = {'status': 'FAIL', 'error': traceback.format_exc()}
                raise
            checks[rid] = check
            if check['status'] == 'FAIL':
                failures.append({'run_id': rid, 'error': 'determinism FAIL'})
            manifest['feature_order_by_run'][rid] = result['feature_cols']
            manifest['split_boundaries'] = {'t1': diag['t1'], 't2': diag['t2']}
            write_json(dest / 'determinism.json', checks)
            event('run_ok', run_id=rid, seconds=result['run_seconds'], determinism=check)
        except Exception as exc:
            failures.append({'run_id': rid, 'error': repr(exc), 'traceback': traceback.format_exc(), 'seconds': round(time.time()-start, 3)})
            event('run_fail', run_id=rid, seconds=round(time.time()-start, 3), error=repr(exc))
        finally:
            signal.setitimer(signal.ITIMER_REAL, 0)
            write_json(dest / 'determinism.json', checks); write_json(dest / 'failures.json', failures)
            write_json(dest / 'manifest.json', manifest); heartbeat(None, None)
    manifest['end_kst'] = now(); write_json(dest / 'manifest.json', manifest)
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
