"""Validation and cumulative cuts for the frozen G2 run grid."""
from collections import Counter
import hashlib
import json
import re

from .keys import MAIN_KEYS, MAIN_MULTIKEY_COLUMNS, REPLICATION_KEYS

FIELDS = {'run_id', 'group', 'scheme', 'model', 'feature_set', 'mode', 'keys', 'windows_s', 'seed', 'cap'}
GROUP_COUNTS = {'main': 25, 'per_key': 45, 'window_ablation': 6, 'replication': 15}
MUST_KEEP = ['per_key conditions pit/pf/fo for card1, addr1, P_emaildomain, DeviceInfo', 'all 15 replication runs']
FROZEN_LIGHTGBM_PARAMS = {'objective': 'binary', 'learning_rate': 0.05, 'num_leaves': 63,
                          'n_estimators': 2000, 'early_stopping_rounds': 100,
                          'deterministic': True, 'num_threads': 8,
                          'note': 'TBD at G2; early stopping on validation PR-AUC only'}


def _signature(group, scheme, feature, mode, keys, windows, seed, cap):
    return (group, scheme, feature, mode, tuple(keys), tuple(windows), seed,
            None if cap is None else tuple(sorted(cap.items())))


def _expected():
    expected = set()
    def add(group, feature, mode, keys, windows, seed):
        scheme = 'replication' if group == 'replication' else 'main'
        cap = {'per_relation': 10, 'total': 50} if scheme == 'replication' and feature != 'raw' else None
        expected.add(_signature(group, scheme, feature, mode, keys, windows, seed, cap))
    for seed in range(5):
        add('main', 'raw', 'none', [], [], seed)
        for mode in ('pit', 'pf'):
            add('main', 'single', mode, ['card1'], [86400], seed)
            add('main', 'multikey', mode, MAIN_MULTIKEY_COLUMNS, [86400, 604800], seed)
        add('replication', 'raw', 'none', [], [], seed)
        for mode in ('pit', 'pf'):
            add('replication', 'replication_union', mode, REPLICATION_KEYS, [86400], seed)
    for key in MAIN_KEYS:
        for mode in ('pit', 'pf', 'fo'):
            for seed in range(3):
                add('per_key', 'single', mode, [key], [86400], seed)
    for window in (86400, 604800):
        for seed in range(3):
            add('window_ablation', 'multikey', 'pit', MAIN_MULTIKEY_COLUMNS, [window], seed)
    return expected


def apply_cuts(grid, upto_stage):
    """Return runs remaining after applying stages through ``upto_stage``."""
    removed = {rid for cut in grid['cut_order'] if cut['stage'] <= upto_stage for rid in cut['remove']}
    return [run for run in grid['runs'] if run['run_id'] not in removed]


def validate_grid(grid: dict) -> list[str]:
    """Return all detected violations; an empty list denotes a valid grid."""
    errors = []
    if not isinstance(grid, dict):
        return ['grid must be an object']
    if grid.get('version') != 'g2-2026-12-02': errors.append('invalid version')
    if grid.get('frozen_at_g2') is not True: errors.append('frozen_at_g2 must be true')
    for name in ('lightgbm_params', 'notes'):
        if name not in grid: errors.append(f'missing {name}')
    params = grid.get('lightgbm_params')
    expected_params = FROZEN_LIGHTGBM_PARAMS
    if not isinstance(params, dict):
        errors.append('lightgbm_params must be an object')
    else:
        if params.keys() != expected_params.keys():
            errors.append('lightgbm_params must contain exactly the frozen keys')
        for name, value in expected_params.items():
            if type(params.get(name)) is not type(value) or params.get(name) != value:
                errors.append(f'lightgbm_params invalid {name}')
    runs = grid.get('runs')
    if not isinstance(runs, list):
        errors.append('runs must be a list')
        runs = []
    if type(grid.get('n_runs')) is not int or grid.get('n_runs') != 91 or len(runs) != 91:
        errors.append(f'n_runs and run count must both be 91 (got {grid.get("n_runs")!r}, {len(runs)})')
    ids = []
    signatures = []
    valid_runs = []
    for i, run in enumerate(runs):
        label = f'run[{i}]'
        if not isinstance(run, dict):
            errors.append(f'{label} must be an object')
            continue
        valid_runs.append(run)
        missing = FIELDS - run.keys()
        if missing: errors.append(f'{label} missing fields: {sorted(missing)}')
        rid = run.get('run_id')
        if not isinstance(rid, str) or not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9_.-]*', rid):
            errors.append(f'{label} has invalid run_id: {rid!r}')
        else: ids.append(rid)
        group, scheme = run.get('group'), run.get('scheme')
        if scheme != ('replication' if group == 'replication' else 'main') or not isinstance(group, str) or group not in GROUP_COUNTS:
            errors.append(f'{label} has invalid group/scheme')
        if run.get('model') != 'lightgbm': errors.append(f'{label} model must be lightgbm')
        feature, mode = run.get('feature_set'), run.get('mode')
        if feature not in ('raw', 'single', 'multikey', 'replication_union'): errors.append(f'{label} invalid feature_set')
        if mode not in ('none', 'pit', 'pf', 'fo') or (mode == 'none') != (feature == 'raw'):
            errors.append(f'{label} invalid mode for feature_set')
        keys, windows, seed, cap = run.get('keys'), run.get('windows_s'), run.get('seed'), run.get('cap')
        if not isinstance(keys, list) or any(not isinstance(k, str) for k in keys):
            errors.append(f'{label} keys must be a list of strings')
        elif scheme not in ('main', 'replication') or any(k not in (MAIN_KEYS if scheme == 'main' else REPLICATION_KEYS) for k in keys):
            errors.append(f'{label} contains keys invalid for scheme {scheme!r}')
        if not isinstance(windows, list) or any(type(w) is not int for w in windows): errors.append(f'{label} windows_s must be a list of integers')
        if type(seed) is not int or seed not in range(5): errors.append(f'{label} invalid seed')
        expected_cap = {'per_relation': 10, 'total': 50} if scheme == 'replication' and feature != 'raw' else None
        if cap != expected_cap or (cap is not None and (not isinstance(cap, dict) or any(type(v) is not int for v in cap.values()))): errors.append(f'{label} invalid cap')
        try:
            if not all(isinstance(v, str) for v in (group, scheme, feature, mode)) or not isinstance(keys, list) or not isinstance(windows, list) or not all(isinstance(k, str) for k in keys) or not all(type(w) is int for w in windows) or type(seed) is not int or (cap is not None and not isinstance(cap, dict)):
                raise TypeError('invalid types')
            sig = _signature(group, scheme, feature, mode, keys, windows, seed, cap)
            hash(sig)
            signatures.append(sig)
        except (TypeError, AttributeError):
            errors.append(f'{label} cannot form a valid configuration')
    if len(ids) != len(set(ids)): errors.append('run_ids must be unique')
    counts = Counter(r.get('group') for r in valid_runs if isinstance(r.get('group'), str))
    if counts != GROUP_COUNTS: errors.append(f'group counts differ from {GROUP_COUNTS}: {dict(counts)}')
    actual, expected = set(signatures), _expected()
    for sig in sorted(expected - actual, key=repr): errors.append(f'missing configuration: {sig!r}')
    for sig in sorted(actual - expected, key=repr): errors.append(f'unexpected configuration: {sig!r}')
    if len(signatures) != len(actual): errors.append('duplicate run configurations')
    try:
        digest = hashlib.sha256(json.dumps(runs, sort_keys=True, separators=(',', ':')).encode()).hexdigest()
        if grid.get('runs_sha256') != digest: errors.append('runs_sha256 does not match runs')
    except (TypeError, ValueError): errors.append('runs cannot be serialized for runs_sha256')
    cuts = grid.get('cut_order')
    if not isinstance(cuts, list) or len(cuts) != 3:
        errors.append('cut_order must contain exactly three stages')
        cuts = cuts if isinstance(cuts, list) else []
    remaining = set(ids)
    for index, cut in enumerate(cuts):
        if not isinstance(cut, dict):
            errors.append(f'cut {index + 1} must be an object')
            continue
        stage = index + 1
        if cut.get('stage') != stage or type(cut.get('stage')) is not int: errors.append(f'cut {stage} has incorrect stage number')
        if not isinstance(cut.get('rule'), str) or not cut['rule']: errors.append(f'cut {stage} must have a rule')
        remove = cut.get('remove')
        if not isinstance(remove, list) or any(not isinstance(x, str) for x in remove):
            errors.append(f'cut {stage} remove must be a list of run_ids')
            continue
        if len(remove) != len(set(remove)): errors.append(f'cut {stage} repeats removal ids')
        invalid = set(remove) - remaining
        if invalid: errors.append(f'cut {stage} removes unknown or already removed ids: {sorted(invalid)}')
        if stage == 1:
            wanted = {r.get('run_id') for r in valid_runs if isinstance(r.get('run_id'), str) and r.get('group') == 'per_key' and r.get('seed') == 2}
        elif stage == 2:
            wanted = {r.get('run_id') for r in valid_runs if isinstance(r.get('run_id'), str) and r.get('group') == 'per_key' and r.get('keys') == ['card1+addr1'] and r.get('mode') == 'fo' and r.get('seed') in (0, 1)}
        else:
            wanted = {r.get('run_id') for r in valid_runs if isinstance(r.get('run_id'), str) and r.get('group') == 'window_ablation'}
        if set(remove) != wanted: errors.append(f'cut {stage} removes the wrong runs')
        remaining -= set(remove)
        target = {1: 76, 2: 74, 3: 68}.get(stage)
        if target is None or type(cut.get('n_runs_after')) is not int or cut.get('n_runs_after') != target or len(remaining) != target:
            errors.append(f'cut {stage} has incorrect resulting size (got {len(remaining)})')
    minimum = grid.get('min_config')
    if (not isinstance(minimum, dict) or set(minimum) != {'n_runs', 'must_keep'}
            or type(minimum.get('n_runs')) is not int or minimum.get('n_runs') != 68
            or not isinstance(minimum.get('must_keep'), list) or minimum.get('must_keep') != MUST_KEEP):
        errors.append('invalid min_config')
    protected = {r.get('run_id') for r in valid_runs if isinstance(r.get('run_id'), str) and (r.get('group') == 'replication' or (r.get('group') == 'per_key' and r.get('keys') in [[k] for k in ('card1', 'addr1', 'P_emaildomain', 'DeviceInfo')] and r.get('mode') in ('pit', 'pf', 'fo') and r.get('seed') in (0, 1)))}
    if not protected <= remaining: errors.append(f'min_config protected runs removed: {sorted(protected - remaining)}')
    return errors
