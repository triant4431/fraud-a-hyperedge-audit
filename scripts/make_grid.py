"""Generate the frozen G2 experiment grid deterministically."""
import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from fraud_a.keys import MAIN_KEYS, MAIN_MULTIKEY_COLUMNS, REPLICATION_KEYS

FROZEN = ROOT / 'configs/grid_g2_frozen.json'


def build_grid():
    runs = []

    def add(group, feature_set, mode, keys, windows, seed):
        scheme = 'replication' if group == 'replication' else 'main'
        cap = {'per_relation': 10, 'total': 50} if scheme == 'replication' and feature_set != 'raw' else None
        key_part = '-'.join(k.replace('+', '-') for k in keys) or 'none'
        window_part = '-'.join(map(str, windows)) or 'none'
        run_id = f'{group}__{scheme}__{feature_set}__{mode}__{key_part}__w{window_part}__s{seed}'
        runs.append(dict(run_id=run_id, group=group, scheme=scheme, model='lightgbm',
                         feature_set=feature_set, mode=mode, keys=list(keys), windows_s=list(windows), seed=seed, cap=cap))

    for seed in range(5):
        add('main', 'raw', 'none', [], [], seed)
        for mode in ('pit', 'pf'):
            add('main', 'single', mode, ['card1'], [86400], seed)
            add('main', 'multikey', mode, MAIN_MULTIKEY_COLUMNS, [86400, 604800], seed)
    for key in MAIN_KEYS:
        for mode in ('pit', 'pf', 'fo'):
            for seed in range(3):
                add('per_key', 'single', mode, [key], [86400], seed)
    for window in (86400, 604800):
        for seed in range(3):
            add('window_ablation', 'multikey', 'pit', MAIN_MULTIKEY_COLUMNS, [window], seed)
    for seed in range(5):
        add('replication', 'raw', 'none', [], [], seed)
        for mode in ('pit', 'pf'):
            add('replication', 'replication_union', mode, REPLICATION_KEYS, [86400], seed)
    cuts = [
        (1, 76, [r['run_id'] for r in runs if r['group'] == 'per_key' and r['seed'] == 2], 'Remove seed 2 from all per-key conditions.'),
        (2, 74, [r['run_id'] for r in runs if r['group'] == 'per_key' and r['keys'] == ['card1+addr1'] and r['mode'] == 'fo' and r['seed'] in (0, 1)], 'Remove card1+addr1 future-only per-key conditions.'),
        (3, 68, [r['run_id'] for r in runs if r['group'] == 'window_ablation'], 'Remove all window ablations.'),
    ]
    params = json.loads((ROOT / 'configs/grid_lgbm.json').read_text())['lightgbm_params']
    return {'version': 'g2-2026-12-02', 'frozen_at_g2': True, 'n_runs': 91,
            'lightgbm_params': params, 'runs': runs,
            'cut_order': [dict(stage=s, n_runs_after=n, remove=ids, rule=rule) for s, n, ids, rule in cuts],
            'min_config': {'n_runs': 68, 'must_keep': ['per_key conditions pit/pf/fo for card1, addr1, P_emaildomain, DeviceInfo', 'all 15 replication runs']},
            'notes': ['Main single card1 pit/pf seeds 0-2 at W=1d have the same feature configuration as per_key card1 pit/pf seeds 0-2. Both remain separate runs because the user locked the count at 91; identical results may be reused. This overlap is an open item for the researcher.'],
            'runs_sha256': hashlib.sha256(json.dumps(runs, sort_keys=True, separators=(',', ':')).encode()).hexdigest()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output', nargs='?', type=Path, default=FROZEN)
    parser.add_argument('--force-overwrite-frozen', action='store_true')
    args = parser.parse_args()
    if args.output.resolve() == FROZEN.resolve() and args.output.exists() and not args.force_overwrite_frozen:
        parser.error('refusing to overwrite the frozen grid without --force-overwrite-frozen')
    args.output.write_text(json.dumps(build_grid(), indent=2) + '\n')
    print(f'{args.output}: 91 runs')


if __name__ == '__main__':
    main()
