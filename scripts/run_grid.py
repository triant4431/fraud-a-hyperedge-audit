"""Execute grid entries from configs/grid_lgbm.json.

Backends:
  numpy_logreg  - box smoke only (no external deps beyond numpy/pandas); NOT the study model.
  lightgbm      - study model; desktop only. Params come from the grid file (TBD at G2).
Data:
  --synthetic N - audit.make_synthetic(N, data_seed, future_signal=True). Never real data here.
  --data PATH   - parquet/csv with the configured columns (desktop, after the data decision).
Feature sets (mode applies to every graph-derived feature):
  raw      : base columns only
  single   : raw + per-key neighbor features (one key at a time) for each window
  multikey : single + multi-key union neighbor features for each window
Writes aggregate outputs <out>/<run_id>/metrics.json and <out>/summary.json (incl. the paired
day-block bootstrap, future minus pit, for every structurally matched pair). Row-level test
predictions (row index, label, day block id, score, fixed validation threshold) go to a SEPARATE
--pred-dir (default <out>.local_predictions) that must stay on the machine that holds the data.
Deterministic given seeds.
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import platform
import re
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from fraud_a import evaluate, split  # noqa: E402
from fraud_a.audit import NumpyLogisticRegression, check_no_label_in_features, make_synthetic  # noqa: E402
from fraud_a.config import load_config  # noqa: E402
from fraud_a.hyperedges import multikey_neighbor_features  # noqa: E402


def build_features(df, run, cfg, base_cols):
    d = cfg["data"]
    parts = [df[base_cols].astype(float).reset_index(drop=True)]
    if run["feature_set"] in ("single", "multikey"):
        for w in run["windows_s"]:
            for k in run["keys"]:
                f = multikey_neighbor_features(df, [k], w, run["mode"], time_col=d["time_col"], amount_col=d["amount_col"])
                f = f.drop(columns=[c for c in f.columns if c.endswith(("_multikey_n", "_nkeys"))])
                parts.append(f.add_prefix(f"{k}__").reset_index(drop=True))
    if run["feature_set"] == "multikey":
        for w in run["windows_s"]:
            f = multikey_neighbor_features(df, run["keys"], w, run["mode"], time_col=d["time_col"], amount_col=d["amount_col"])
            parts.append(f.add_prefix("mk__").reset_index(drop=True))
    return pd.concat(parts, axis=1)


def make_model(backend, seed, params):
    if backend == "numpy_logreg":
        return NumpyLogisticRegression(seed=seed)
    import lightgbm as lgb  # desktop only
    p = {k: v for k, v in params.items() if k not in ("note", "n_estimators", "early_stopping_rounds")}
    return lgb.LGBMClassifier(n_estimators=params["n_estimators"], random_state=seed, verbose=-1, **p)


def run_one(df, run, cfg, backend, params, base_cols):
    d, s, e = cfg["data"], cfg["split"], cfg["eval"]
    check_no_label_in_features(d["label_col"], base_cols, run["keys"], (d["time_col"], d["amount_col"]))
    t1, t2 = split.time_boundaries(df[d["time_col"]], s["train_frac"], s["valid_frac"])
    g = split.assign_split(df[d["time_col"]], t1, t2).to_numpy()
    tr, va, te = g == "train", g == "valid", g == "test"
    X = build_features(df, run, cfg, base_cols)
    y = df[d["label_col"]].to_numpy()
    m = make_model(backend, run["seed"], params)
    t0 = time.time()
    if backend == "lightgbm":
        import lightgbm as lgb
        m.fit(X[tr], y[tr], eval_set=[(X[va], y[va])], eval_metric="average_precision",
              callbacks=[lgb.early_stopping(params["early_stopping_rounds"], verbose=False)])
    else:
        m.fit(X.to_numpy()[tr], y[tr])
    sv = np.asarray(m.predict_proba(X[va] if backend == "lightgbm" else X.to_numpy()[va]))[:, 1]
    st = np.asarray(m.predict_proba(X[te] if backend == "lightgbm" else X.to_numpy()[te]))[:, 1]
    thr = evaluate.threshold_at_fpr(y[va], sv, e["fpr_target"])
    rates = evaluate.rates_at_threshold(y[te], st, thr)
    pred = {"row": np.flatnonzero(te), "y": y[te], "score": st, "threshold": np.float64(thr),
            "block": np.asarray(evaluate.block_ids(df.loc[te, d["time_col"]], e["block_seconds"]))}
    return pred, {"run": run, "backend": backend, "n_features": X.shape[1], "feature_cols": list(X.columns),
            "n": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum()),
                  "test_pos": int(y[te].sum())},
            "threshold_valid_fpr": thr, "test": {**{k: float(v) for k, v in rates.items()},
                                                   "ap": float(evaluate.average_precision(y[te], st))},
            "fit_seconds": round(time.time() - t0, 3)}


SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _match_key(run):
    return json.dumps({k: v for k, v in run.items() if k not in ("run_id", "mode")}, sort_keys=True)


def paired_analysis(preds, runs, cfg):
    """Paired day-block bootstrap of test recall, future minus pit.

    Pairs are matched on run metadata: modes future/pit, every other field identical.
    """
    e, h = cfg["eval"], cfg["hypotheses"]
    pit = {}
    for rid, run in runs.items():
        if run["mode"] == "pit" and rid in preds:
            if _match_key(run) in pit:
                raise ValueError(f"ambiguous pit match for {rid}")
            pit[_match_key(run)] = rid
    pairs = []
    for rid in sorted(preds):
        run = runs[rid]
        if run["mode"] != "future" or _match_key(run) not in pit:
            continue
        prid = pit[_match_key(run)]
        f, p = preds[rid], preds[prid]
        if not (np.array_equal(f["row"], p["row"]) and np.array_equal(f["y"], p["y"])
                and np.array_equal(f["block"], p["block"])):
            raise ValueError(f"misaligned pair {rid}")
        seed = int(run["seed"])
        b = evaluate.paired_block_bootstrap(f["y"], f["score"], p["score"], float(f["threshold"]),
                                            float(p["threshold"]), f["block"], e["n_boot"], seed)
        pairs.append({"future": rid, "pit": prid, "diff": b["diff"],
                      "ci": [float(x) for x in b["ci"]], "n_blocks": b["n_blocks"], "n_skipped": b["n_skipped"],
                      "n_boot": e["n_boot"], "bootstrap_seed": seed,
                      "decision": evaluate.decide_h_a1(*b["ci"], h["h_a1_supported_if_ci_lower_gt"],
                                                       h["equivalence_band"])})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(ROOT / "configs/grid_lgbm.json"))
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.toml"))
    ap.add_argument("--backend", choices=["numpy_logreg", "lightgbm"], required=True)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--synthetic", type=int)
    src.add_argument("--data")
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--select", default="*", help="fnmatch pattern on run_id")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out", required=True)
    ap.add_argument("--pred-dir", help="row-level predictions; keep local (default <out>.local_predictions)")
    ap.add_argument("--base-cols", default="TransactionAmt")
    a = ap.parse_args()
    cfg, grid = load_config(a.config), json.loads(Path(a.grid).read_text())
    if a.synthetic:
        df, data_desc = make_synthetic(a.synthetic, a.data_seed, True), {"synthetic_n": a.synthetic, "data_seed": a.data_seed}
    else:
        p = Path(a.data)
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        data_desc = {"path": str(p)}
    runs = [r for r in grid["runs"] if fnmatch.fnmatch(r["run_id"], a.select)][: a.limit]
    ids = [r["run_id"] for r in runs]
    dups = sorted({i for i in ids if ids.count(i) > 1})
    if dups:
        raise SystemExit(f"duplicate run_id(s): {dups}")
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    pred_dir = Path(a.pred_dir) if a.pred_dir else out.with_name(out.name + ".local_predictions")
    pred_dir.mkdir(parents=True, exist_ok=False)
    results, failures, preds = [], [], {}
    for r in runs:
        rid = r["run_id"]
        try:
            if not SAFE_ID.fullmatch(rid):
                raise ValueError(f"unsafe run_id {rid!r}")
            pred, res = run_one(df, r, cfg, a.backend, grid["lightgbm_params"], a.base_cols.split(","))
            (out / rid).mkdir()
            (out / rid / "metrics.json").write_text(json.dumps(res, indent=2, default=float) + "\n")
            np.savez(pred_dir / f"{rid}.npz", **pred)
            results.append(res)  # register only after both artifacts are saved
            preds[rid] = pred
            print(f"{rid}: recall@fpr={res['test']['recall']:.4f} ap={res['test']['ap']:.4f}")
        except Exception as ex:  # keep failures
            failures.append({"run_id": rid, "error": repr(ex)})
            print(f"{rid}: FAILED {ex!r}")
    pairs = paired_analysis(preds, {r["run_id"]: r for r in runs}, cfg)
    for p in pairs:
        print(f"PAIR {p['future']} - pit: diff={p['diff']:.4f} ci={p['ci']} -> {p['decision']}")
    summary = {"grid_version": grid["version"], "grid_frozen": grid["frozen_at_g2"], "backend": a.backend,
               "data": data_desc, "pred_dir_local_only": str(pred_dir), "python": platform.python_version(), "numpy": np.__version__,
               "pandas": pd.__version__, "n_ok": len(results), "failures": failures,
               "rows": [{"run_id": x["run"]["run_id"], **x["test"]} for x in results], "pairs": pairs}
    (out / "summary.json").write_text(json.dumps(summary, indent=2, default=float) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
