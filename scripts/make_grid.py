"""Generate the pre-registration candidate run grid (configs/grid_lgbm.json). Deterministic.
Feature sets: raw | raw+single-key PIT aggregates | raw+single+multi-key hyperedge features.
Mode (pit/future) applies to every graph-derived feature, so mode is the ONLY difference within a pair.
Final grid is frozen at G2; this file is a candidate."""
import json
import sys
from pathlib import Path

KEYS = ["card1", "DeviceInfo", "P_emaildomain", "addr1"]
WINDOWS = [86400, 604800]
SEEDS = [0, 1, 2, 3, 4]
runs = []


def add(group, feature_set, mode, seed, keys=KEYS, windows=WINDOWS):
    rid = f"{group}__{feature_set}__{mode}__w{'-'.join(str(w // 86400) + 'd' for w in windows)}__k{len(keys)}__s{seed}"
    if keys != KEYS:
        rid += "__drop-" + "-".join(k for k in KEYS if k not in keys)
    runs.append({"run_id": rid, "group": group, "model": "lightgbm", "feature_set": feature_set, "mode": mode,
                 "keys": list(keys), "windows_s": list(windows), "seed": seed})


for s in SEEDS:
    add("main", "raw", "none", s)
    for m in ["pit", "future"]:
        add("main", "single", m, s)
        add("main", "multikey", m, s)
for k in KEYS:  # key-type ablation, pit only
    for s in SEEDS[:3]:
        add("ablation_key", "multikey", "pit", s, keys=[x for x in KEYS if x != k])
for w in WINDOWS:  # window ablation, pit only
    for s in SEEDS[:3]:
        add("ablation_window", "multikey", "pit", s, windows=[w])

out = {"version": "candidate-2026-12-01", "frozen_at_g2": False, "n_runs": len(runs),
       "lightgbm_params": {"objective": "binary", "learning_rate": 0.05, "num_leaves": 63, "n_estimators": 2000,
                           "early_stopping_rounds": 100, "deterministic": True, "num_threads": 8,
                           "note": "TBD at G2; early stopping on validation PR-AUC only"},
       "runs": runs}
path = Path(sys.argv[1] if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "configs" / "grid_lgbm.json")
path.write_text(json.dumps(out, indent=2) + "\n")
print(path, len(runs))
