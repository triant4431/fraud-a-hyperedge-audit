"""Disjoint early-stopping and threshold-calibration sensitivity driver."""
from __future__ import annotations
import argparse
import json
import os
import platform
import signal
import sys
import time
import traceback
from pathlib import Path

import lightgbm
import numpy as np
import pandas as pd

from run_grid import ROOT, SAFE_ID, build_features
from rerun_replication import IEEE, now, sha, write_json, memory
from fraud_a import data, evaluate, keys, split
from fraud_a.config import load_config
from fraud_a.lgbm import NativeLGBM, merged_params

FROZEN = Path('/workspace/research/hyperedge/runs/f1fpr-rerun-20261202')


def validation_partition(times):
    times = np.asarray(times)
    if not len(times) or not np.isfinite(times).all():
        raise ValueError('validation times must be nonempty and finite')
    cutoff = np.sort(times)[len(times) // 2]
    early, late = times < cutoff, times >= cutoff
    assert np.all(early ^ late)
    assert not early.any() or not late.any() or times[early].max() < times[late].min()
    return cutoff, early, late


def eligibility(y, early, late):
    y = np.asarray(y)
    eneg, lneg = int(np.sum(y[early] == 0)), int(np.sum(y[late] == 0))
    reasons = {'A': [], 'B': []}
    if len(np.unique(y[early])) < 2:
        reasons['A'].append('early validation lacks a class')
    if lneg < 100:
        for p in reasons: reasons[p].append('late validation has fewer than 100 negatives')
    return {'early_n': int(early.sum()), 'early_n_neg': eneg,
            'late_n': int(late.sum()), 'late_n_neg': lneg,
            'early_low_negatives': 0 < eneg < 100 and len(np.unique(y[early])) == 2,
            'unavailable': {p: bool(v) for p, v in reasons.items()}, 'reasons': reasons}


def protocol(yv, sv, yt, st, threshold, late):
    lm = evaluate.classification_at_threshold(yv[late], sv[late], threshold) if late.any() else None
    return {'threshold': threshold, 'late_validation': lm,
            'test': evaluate.classification_at_threshold(yt, st, threshold)}


def calibrated(yv, sv, yt, st, late):
    threshold = evaluate.threshold_at_fpr(yv[late], sv[late], .01)
    neg = np.sort(sv[late][yv[late] == 0])[::-1]
    forbidden = neg[int(np.floor(.01 * len(neg)))]
    result = protocol(yv, sv, yt, st, threshold, late)
    assert result['late_validation']['fp'] <= int(np.floor(.01 * len(neg)))
    assert threshold == np.nextafter(forbidden, np.inf)
    assert not np.any(sv[late][(yv[late] == 0) & (sv[late] == forbidden)] >= threshold)
    result['calibration_check'] = 'PASS'
    return result


def reproduce(yv, sv, yt, st, late, stored):
    threshold = evaluate.threshold_at_fpr(yv, sv, .01)
    result = protocol(yv, sv, yt, st, threshold, late)
    full = evaluate.classification_at_threshold(yv, sv, threshold)
    result['full_validation'] = full
    pairs = [(threshold, stored['threshold_valid_fpr'])]
    for k in ('fpr', 'recall', 'n_pos', 'n_neg', 'n_flagged'):
        actual = evaluate.rates_at_threshold(yt, st, threshold)[k]
        pairs.append((actual, stored['test_all'][k]))
    for k in ('tp', 'fp', 'tn', 'fn', 'n_flagged', 'fpr', 'recall'):
        pairs.append((result['test'][k], stored['classification']['all']['valid_fpr'][k]))
    diffs = [abs(float(a) - float(b)) if a is not None and b is not None else float('inf') for a, b in pairs]
    maximum = max(diffs)
    result['reproduction'] = {'status': 'PASS' if np.isfinite(maximum) and maximum <= 1e-12 else 'FAIL', 'max_abs_diff': maximum}
    return result


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--run-dir', required=True)
    ap.add_argument('--seeds', default='0,1,2,3,4')
    ap.add_argument('--arms', default='raw,pit,pf')
    ap.add_argument('--frozen-rerun-dir', default=str(FROZEN))
    ap.add_argument('--smoke-rows', type=int)
    a = ap.parse_args(argv)
    dest = Path(a.run_dir).resolve()
    frozen = Path(a.frozen_rerun_dir).resolve()
    frozen_g2 = Path('/workspace/research/hyperedge/runs/g2-91-lgbm-20261202')
    forbidden = [ROOT, Path('/workspace/research/hyperedge/data'), frozen, frozen_g2, frozen_g2.with_name(frozen_g2.name + '.local_predictions')]
    if any(dest == p or dest.is_relative_to(p) or p.is_relative_to(dest) for p in forbidden):
        ap.error('run-dir must not be the repository, raw data, or a frozen run directory')
    seeds, arms = [int(x) for x in a.seeds.split(',')], a.arms.split(',')
    if not seeds or len(set(seeds)) != len(seeds) or set(seeds) - set(range(5)) or not arms or len(set(arms)) != len(arms) or set(arms) - {'raw', 'pit', 'pf'}:
        ap.error('invalid or duplicate arms/seeds')
    if dest == frozen or dest.is_relative_to(frozen) or frozen.is_relative_to(dest): ap.error('run-dir overlaps frozen rerun')
    grid_path, cfg_path = ROOT / 'configs/grid_g2_frozen.json', ROOT / 'configs/experiment.toml'
    grid, cfg = json.loads(grid_path.read_text()), load_config(cfg_path)
    params = merged_params(grid['lightgbm_params'])
    baseline = json.loads((frozen / 'manifest.json').read_text())
    checks = json.loads((frozen / 'determinism.json').read_text())
    all_runs = [r for r in grid['runs'] if r['group'] == 'replication']
    if len(all_runs) != 15 or set(checks) != {r['run_id'] for r in all_runs} or any(v['status'] != 'PASS' or any(x != 0 for x in v['max_abs_diff'].values()) for v in checks.values()):
        raise ValueError('baseline determinism preflight failed')
    hashes = {'grid': sha(grid_path), 'experiment': sha(cfg_path)}
    if any(hashes[k] != baseline['config_sha256'][k]['repo'] or hashes[k] != baseline['config_sha256'][k]['frozen'] for k in hashes): raise ValueError('config hash mismatch')
    inputs = {name: sha(IEEE / name) for name in ('train_transaction.csv', 'train_identity.csv')}
    if inputs != baseline['input_sha256']: raise ValueError('input hash mismatch')
    if lightgbm.__version__ != '4.7.0' or min(int(params['num_threads']), os.cpu_count() or 1) != baseline['effective_threads']: raise ValueError('version or thread mismatch')
    planned = [r for arm in arms for seed in seeds for r in all_runs if r['seed'] == seed and ('raw' if r['feature_set'] == 'raw' else r['mode']) == arm]
    if len(planned) != len(arms)*len(seeds) or any(not SAFE_ID.fullmatch(r['run_id']) for r in planned): raise ValueError('invalid grid')
    dest.mkdir(parents=True, exist_ok=False)
    (dest/'out').mkdir(); (dest/'arrays').mkdir()
    try:
        import subprocess
        revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=ROOT, text=True).strip()
    except Exception:
        revision = None
    manifest = {'code_revision': revision, 'start_kst': now(), 'python': platform.python_version(), 'numpy': np.__version__, 'pandas': pd.__version__, 'lightgbm': lightgbm.__version__, 'effective_threads': baseline['effective_threads'], 'config_sha256': hashes, 'input_sha256': inputs, 'smoke_rows': a.smoke_rows, 'planned_run_ids': [r['run_id'] for r in planned]}
    failures = []
    def event(kind, **kw):
        record = {'ts': now(), 'kind': kind, **memory(), **kw}
        with (dest/'events.jsonl').open('a') as f: f.write(json.dumps(record)+'\n')
        print(json.dumps(record), flush=True)
    def heartbeat(rid=None, started=None):
        write_json(dest/'heartbeat.json', {'ts': now(), 'run_id': rid, 'elapsed_s': time.time()-started if started else None, 'n_fail': len(failures), 'n_planned': len(planned), **memory()})
    write_json(dest/'manifest.json', manifest); write_json(dest/'failures.json', failures); heartbeat()
    try:
        df, _ = data.load_ieee(IEEE, a.smoke_rows)
        d = cfg['data']; y = df[d['label_col']].to_numpy(); times = df[d['time_col']].to_numpy()
        t1, t2 = split.scheme_boundaries(df[d['time_col']], 'replication')
        groups = split.assign_split(df[d['time_col']], t1, t2).to_numpy()
        tr, va, te = (groups == s for s in ('train', 'valid', 'test'))
        if va.sum() != 88581 or te.sum() != 88581: raise ValueError('validation/test row count mismatch')
        for run in all_runs:
            with np.load(frozen/'arrays'/f"{run['run_id']}.npz", allow_pickle=False) as arr:
                for name, mask in [('valid', va), ('test', te)]:
                    for field, value in [('row', np.flatnonzero(mask)), ('y', y[mask]), ('time', times[mask])]:
                        if not np.array_equal(arr[f'{name}_{field}'], value): raise ValueError(f"alignment mismatch {run['run_id']} {name}_{field}")
        cutoff, early, late = validation_partition(times[va]); eligible = eligibility(y[va], early, late)
        manifest.update(cutoff=cutoff, split_boundaries={'t1': t1, 't2': t2}, validation=eligible, preflight='PASS')
        write_json(dest/'manifest.json', manifest)
    except Exception as exc:
        failures.append({'stage': 'preflight', 'error': repr(exc), 'traceback': traceback.format_exc()})
        event('preflight_fail', error=repr(exc)); write_json(dest/'failures.json', failures)
        manifest['preflight'] = 'FAIL'; manifest['end_kst'] = now(); write_json(dest/'manifest.json', manifest); return 1
    current = None; started = None
    def guard(signum, frame):
        heartbeat(current, started); m = memory()
        if m['rss_mb'] > 5120 or m['mem_available_mb'] < 600 or time.time()-started > 900: raise TimeoutError(f'resource guard: {m}')
    signal.signal(signal.SIGALRM, guard)
    for arm in arms:
        runs = [r for r in planned if ('raw' if r['feature_set'] == 'raw' else r['mode']) == arm]
        try:
            current = runs[0]['run_id']; started = time.time(); guard(None, None); signal.setitimer(signal.ITIMER_REAL, 5, 5)
            frame = keys.add_composite_keys(df) if 'card1+addr1' in runs[0]['keys'] else df
            X = build_features(frame, runs[0], cfg, ['TransactionAmt'])
            signal.setitimer(signal.ITIMER_REAL, 0)
            for run in runs:
                if list(X.columns) != baseline['feature_order_by_run'][run['run_id']]: raise ValueError('feature order mismatch')
        except Exception as exc:
            signal.setitimer(signal.ITIMER_REAL, 0)
            for run in runs: failures.append({'run_id': run['run_id'], 'stage': 'features', 'error': repr(exc), 'traceback': traceback.format_exc()})
            event('feature_fail', arm=arm, error=repr(exc)); continue
        for run in runs:
            current = run['run_id']; started = time.time(); event('run_start', run_id=current); heartbeat(current, started)
            try:
                guard(None, None); signal.setitimer(signal.ITIMER_REAL, 5, 5)
                stored = json.loads((frozen/'out'/current/'metrics.json').read_text())
                with np.load(frozen/'arrays'/f'{current}.npz', allow_pickle=False) as arr:
                    sv, st = arr['valid_score'], arr['test_score']
                R = reproduce(y[va], sv, y[te], st, late, stored)
                if R['reproduction']['status'] != 'PASS': failures.append({'run_id': current, 'error': 'R reproduction FAIL'})
                B = None if eligible['unavailable']['B'] else calibrated(y[va], sv, y[te], st, late)
                A = None; iteration = None
                if not eligible['unavailable']['A']:
                    model = NativeLGBM(grid['lightgbm_params'], run['seed'])
                    valid_rows = np.flatnonzero(va); model.fit(X[tr], y[tr], X.iloc[valid_rows[early]], y[va][early])
                    iteration = model.best_iteration
                    sa_late = model.predict_proba(X.iloc[valid_rows[late]])[:, 1]; sa_test = model.predict_proba(X[te])[:, 1]
                    sa = np.zeros(va.sum()); sa[late] = sa_late
                    A = calibrated(y[va], sa, y[te], sa_test, late)
                    np.savez(dest/'arrays'/f'{current}.npz', late_row=valid_rows[late], late_y=y[va][late], late_score=sa_late, late_time=times[va][late], test_row=np.flatnonzero(te), test_y=y[te], test_score=sa_test, test_time=times[te], early_mask=early, late_mask=late, cutoff=cutoff)
                else:
                    np.savez(dest/'arrays'/f'{current}.npz', early_mask=early, late_mask=late, cutoff=cutoff)
                protocols = {'R': R, 'A': A, 'B': B}
                diff = lambda p,q: 100*(protocols[p]['test']['fpr']-protocols[q]['test']['fpr']) if protocols[p] and protocols[q] else None
                metrics = {'run': run, 'cutoff': cutoff, **eligible, 'protocols': protocols, 'best_iteration': {'R': stored['best_iteration'], 'A': iteration, 'B': stored['best_iteration'], 'A_minus_R': iteration-stored['best_iteration'] if iteration is not None else None}, 'test_fpr_diff_pp': {'A_minus_R': diff('A','R'), 'B_minus_R': diff('B','R'), 'A_minus_B': diff('A','B')}}
                out = dest/'out'/current; out.mkdir(); write_json(out/'metrics.json', metrics)
                signal.setitimer(signal.ITIMER_REAL, 0); event('run_done', run_id=current, seconds=round(time.time()-started,3), reproduction=R['reproduction']['status'], cutoff=float(cutoff), early_n=int(early.sum()), late_n=int(late.sum()), test_fpr={p: protocols[p]['test']['fpr'] if protocols[p] else None for p in protocols}, differences_pp=metrics['test_fpr_diff_pp'], best_iteration=metrics['best_iteration'])
            except Exception as exc:
                failures.append({'run_id': current, 'error': repr(exc), 'traceback': traceback.format_exc()}); event('run_fail', run_id=current, error=repr(exc))
            finally:
                signal.setitimer(signal.ITIMER_REAL, 0); write_json(dest/'failures.json', failures); heartbeat()
        del X
    manifest['end_kst'] = now(); write_json(dest/'manifest.json', manifest); write_json(dest/'failures.json', failures)
    return int(bool(failures))

if __name__ == '__main__': sys.exit(main())
