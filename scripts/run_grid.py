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
from fraud_a import evaluate, split, keys, coldstart, grid as grid_module, data  # noqa: E402
from fraud_a.audit import NumpyLogisticRegression, check_no_label_in_features, make_synthetic  # noqa: E402
from fraud_a.config import load_config  # noqa: E402
from fraud_a.hyperedges import multikey_neighbor_features, replication_neighbor_features  # noqa: E402
from fraud_a.lgbm import NativeLGBM, merged_params  # noqa: E402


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
    if run["feature_set"] == "replication_union":
        for w in run["windows_s"]:
            f = replication_neighbor_features(df, run["keys"], w, run["mode"], time_col=d["time_col"], id_col=d["id_col"], amount_col=d["amount_col"], per_relation_cap=run["cap"]["per_relation"], total_cap=run["cap"]["total"])
            parts.append(f.add_prefix("rep__").reset_index(drop=True))
    return pd.concat(parts, axis=1)


def make_model(backend, seed, params):
    if backend == "numpy_logreg":
        return NumpyLogisticRegression(seed=seed)
    return NativeLGBM(params, seed)


def run_one(df, run, cfg, backend, params, base_cols, file_end=None, return_diagnostics=False):
    d, s, e = cfg["data"], cfg["split"], cfg["eval"]
    check_no_label_in_features(d["label_col"], base_cols, run["keys"], (d["time_col"], d["amount_col"]))
    keys.validate_keys(run["keys"], run["scheme"])
    if run.get("cap") is not None and run["scheme"] == "main":
        raise ValueError("main runs cannot use caps")
    if "card1+addr1" in run["keys"]:
        df = keys.add_composite_keys(df)
    t1, t2 = split.scheme_boundaries(df[d["time_col"]], run["scheme"])
    g = split.assign_split(df[d["time_col"]], t1, t2).to_numpy()
    tr, va, te = g == "train", g == "valid", g == "test"
    X = build_features(df, run, cfg, base_cols)
    y = df[d["label_col"]].to_numpy()
    m = make_model(backend, run["seed"], params)
    t0 = time.time()
    if backend == "lightgbm":
        m.fit(X[tr], y[tr], X[va], y[va])
    else:
        m.fit(X.to_numpy()[tr], y[tr])
    sv = np.asarray(m.predict_proba(X[va] if backend == "lightgbm" else X.to_numpy()[va]))[:, 1]
    st = np.asarray(m.predict_proba(X[te] if backend == "lightgbm" else X.to_numpy()[te]))[:, 1]
    thr = evaluate.threshold_at_fpr(y[va], sv, e["fpr_target"])
    times = df.loc[te, d["time_col"]].to_numpy()
    end = float(df[d["time_col"]].max() if file_end is None else file_end)
    complete = keys.complete_window_mask(times, max(run["windows_s"], default=0), end)
    def metrics(mask):
        return {**evaluate.rates_at_threshold(y[te][mask], st[mask], thr),
                "ap": evaluate.average_precision(y[te][mask], st[mask])}
    pred = {"row": np.flatnonzero(te), "y": y[te], "score": st, "threshold": np.float64(thr),
            "time": times, "block": np.asarray(evaluate.block_ids(times, e["block_seconds"]))}
    result = {"run": run, "backend": backend, "scheme": run["scheme"], "file_end": end,
            **({"best_iteration": m.best_iteration, "lightgbm_version": m.lightgbm_version} if backend == "lightgbm" else {}),
            "n_complete_test_rows": int(complete.sum()), "n_features": X.shape[1], "feature_cols": list(X.columns),
            "n": {"train": int(tr.sum()), "valid": int(va.sum()), "test": int(te.sum()), "test_pos": int(y[te].sum())},
            "threshold_valid_fpr": thr, "test_all": metrics(np.ones(len(times), dtype=bool)),
            "test_complete": metrics(complete), "fit_seconds": round(time.time() - t0, 3)}
    if not return_diagnostics:
        return pred, result
    gain = np.asarray(m.gain_importance()) if backend == "lightgbm" else np.zeros(X.shape[1])
    # Retain all neighbor-count columns (including relation counts, proxies for saturation)
    # plus the eight highest gain features, in original feature order.
    top = set(np.argsort(-gain, kind="stable")[:8].tolist())
    selected = [i for i, col in enumerate(X.columns) if i in top or col.endswith(("_n", "_nkeys")) or "cap" in col.lower()]
    cols = [str(X.columns[i]) for i in selected]
    valid_times = df.loc[va, d["time_col"]].to_numpy()
    diag = {"valid_row": np.flatnonzero(va), "valid_y": y[va], "valid_score": sv,
            "valid_time": valid_times, "valid_block": evaluate.block_ids(valid_times, e["block_seconds"]),
            **{"test_" + k: v for k, v in pred.items() if k != "threshold"},
            "test_complete": complete, "valid_features": X.iloc[np.flatnonzero(va), selected].to_numpy(dtype=np.float32),
            "test_features": X.iloc[np.flatnonzero(te), selected].to_numpy(dtype=np.float32),
            "diagnostic_feature_cols": np.asarray(cols), "feature_cols": np.asarray(X.columns, dtype=str),
            "gain_importance": gain, "best_iteration": getattr(m, "best_iteration", None),
            "t1": t1, "t2": t2}
    return pred, result, diag


SAFE_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*")


def _match_key(run):
    return json.dumps({k: v for k, v in run.items() if k not in ("run_id", "mode")}, sort_keys=True)


def paired_analysis(preds, runs, cfg, file_end=None):
    """Return matched L and A estimates and preregistered per-seed contrasts."""
    e, h = cfg["eval"], cfg["hypotheses"]
    def aligned(items):
        first = items[0]
        if any(not all(np.array_equal(first[k], p[k]) for k in ("row", "y", "block", "time")) for p in items[1:]):
            raise ValueError("misaligned pair")
    def outcome(b):
        decision, unavailable = evaluate.decide_h_a1_or_unavailable(
            *b["ci"], h["h_a1_supported_if_ci_lower_gt"], h["equivalence_band"])
        return {**b, "decision": decision, "ci_unavailable": unavailable}
    def calculate(items, windows, seed, contrast=False, alpha=.05):
        aligned(items)
        first = items[0]
        end = float(np.max(first["time"]) if file_end is None else file_end)
        result = {}
        for name, mask in (("all", np.ones(len(first["y"]), dtype=bool)), ("complete", keys.complete_window_mask(first["time"], max(windows, default=0), end))):
            if not mask.any():
                b = {"diff": float("nan"), "ci": [float("nan"), float("nan")], "n_blocks": 0, "n_skipped": e["n_boot"]}
            elif contrast:
                b = evaluate.leak_contrast_bootstrap(first["y"][mask], *(p["score"][mask] for p in items), *(float(p["threshold"]) for p in items), first["block"][mask], e["n_boot"], seed, alpha=alpha)
            else:
                b = evaluate.paired_block_bootstrap(first["y"][mask], items[0]["score"][mask], items[1]["score"][mask], float(items[0]["threshold"]), float(items[1]["threshold"]), first["block"][mask], e["n_boot"], seed, alpha=alpha)
            result[name] = outcome(b)
        return result
    pit = {}
    for rid, r in runs.items():
        if r["mode"] == "pit" and rid in preds and r["group"] in ("main", "per_key"):
            match = _match_key(r)
            if match in pit: raise ValueError(f"ambiguous pit match for {rid}")
            pit[match] = rid
    pairs = []
    for rid, r in runs.items():
        if rid not in preds or r["group"] not in ("main", "per_key") or r["mode"] not in ("pf", "fo") or _match_key(r) not in pit:
            continue
        other = pit[_match_key(r)]
        pairs.append({"kind": "L" if r["mode"] == "pf" else "A", "run_id": rid, "pit": other, "seed": r["seed"], **calculate([preds[rid], preds[other]], r["windows_s"], r["seed"])})
    contrasts = []
    seeds = sorted({r["seed"] for r in runs.values() if r["group"] == "per_key"})
    for seed in seeds:
        for a, b in (evaluate.MAIN_PAIR, *evaluate.SECONDARY_PAIRS):
            alpha = evaluate.pair_alpha(a, b)
            found = []
            for key, mode in ((a, "pf"), (a, "pit"), (b, "pf"), (b, "pit")):
                matches = [rid for rid, r in runs.items() if r["group"] == "per_key" and r["seed"] == seed and tuple(r["keys"]) == (key,) and r["mode"] == mode and rid in preds]
                if len(matches) > 1: raise ValueError("ambiguous contrast input")
                found.append(matches[0] if matches else None)
            record = {"keys": [a, b], "seed": seed, "alpha": alpha, "inputs": found}
            if None in found:
                record["status"] = "missing_inputs"
            else:
                configurations = [runs[rid] for rid in found]
                comparable = lambda r: {k: v for k, v in r.items() if k not in ("run_id", "mode", "keys")}
                if any(comparable(r) != comparable(configurations[0]) for r in configurations[1:]):
                    raise ValueError("misaligned contrast metadata")
                record.update(status="ok", **calculate([preds[rid] for rid in found], configurations[0]["windows_s"], seed, True, alpha))
            contrasts.append(record)
    return {"pairs": pairs, "contrasts": contrasts, "note": "Contrasts are reported per seed; pooling across seeds is not decided."}


def json_safe(value):
    """Convert NumPy values and nonfinite floats to strict JSON-compatible values."""
    if isinstance(value, np.ndarray):
        return json_safe((value.astype(float) if np.issubdtype(value.dtype, np.floating) else value).tolist())
    if isinstance(value, np.floating):
        return json_safe(float(value))
    if isinstance(value, np.generic):
        return json_safe(value.item())
    if isinstance(value, float):
        return value if np.isfinite(value) else None
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return value


def cold_start_analysis(df, preds, runs, cfg):
    """Compare raw and PIT models within cold and warm test groups per seed."""
    records = []
    main = [r for r in runs.values() if r['group'] == 'main' and r['run_id'] in preds]
    for aug in main:
        if aug['mode'] != 'pit' or not ((aug['feature_set'] == 'single' and tuple(aug['keys']) == ('card1',) and aug['windows_s'] == [86400]) or (aug['feature_set'] == 'multikey' and tuple(aug['keys']) == tuple(keys.MAIN_MULTIKEY_COLUMNS) and aug['windows_s'] == [86400, 604800])):
            continue
        matches = [r for r in main if r['seed'] == aug['seed'] and r['feature_set'] == 'raw' and r['mode'] == 'none']
        if not matches:
            continue
        if len(matches) != 1:
            raise ValueError('ambiguous cold-start raw input')
        base = matches[0]
        pb, pa = preds[base['run_id']], preds[aug['run_id']]
        if any(not np.array_equal(pb[k], pa[k]) for k in ('row', 'y', 'block', 'time')):
            raise ValueError('misaligned cold-start inputs')
        c = cfg['cold_start']
        groups, counts = coldstart.cold_start_eval_groups(df, c['key'], cfg['data']['time_col'], c['k'], c['warmup_seconds'], rows=pb['row'])
        boot = coldstart.did_block_bootstrap(pb['y'], pb['score'], pa['score'], float(pb['threshold']), float(pa['threshold']), groups, pb['block'], cfg['eval']['n_boot'], aug['seed'])
        no_positives = [name for name in ('cold', 'warm') if not np.any((groups == name) & (pb['y'] == 1))]
        ci_missing = not np.isfinite(boot['ci']).all()
        record = {'seed': aug['seed'], 'feature_set': aug['feature_set'], 'base': base['run_id'], 'aug': aug['run_id'], 'counts': counts, **boot, 'unavailable': bool(no_positives) or ci_missing}
        if no_positives:
            record['reason'] = 'no positives in ' + ' and '.join(no_positives) + ' group'
        elif ci_missing:
            record['reason'] = 'no bootstrap samples with positives in both groups'
        records.append(record)
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", default=str(ROOT / "configs/grid_g2_frozen.json"))
    ap.add_argument("--config", default=str(ROOT / "configs/experiment.toml"))
    ap.add_argument("--backend", choices=["numpy_logreg", "lightgbm"])
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--synthetic", type=int)
    src.add_argument("--data")
    src.add_argument("--ieee-dir")
    ap.add_argument("--max-rows", type=int)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data-seed", type=int, default=42)
    ap.add_argument("--select", default="*", help="fnmatch pattern on run_id")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--out")
    ap.add_argument("--pred-dir")
    ap.add_argument("--base-cols", default="TransactionAmt")
    a = ap.parse_args()
    cfg, grid = load_config(a.config), json.loads(Path(a.grid).read_text())
    runs = [r for r in grid["runs"] if fnmatch.fnmatch(r["run_id"], a.select)][:a.limit]
    if a.dry_run:
        errors = grid_module.validate_grid(grid)
        if errors: raise SystemExit("\n".join(errors))
        print(f"Validated {len(grid['runs'])} runs; selected {len(runs)}")
        return 0
    try:
        merged_params(grid.get("lightgbm_params"))
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not a.backend or not a.out or (a.synthetic is None and not a.data and not a.ieee_dir):
        ap.error("--backend, --out and one data source are required unless --dry-run")
    if a.max_rows is not None and not a.ieee_dir: ap.error("--max-rows requires --ieee-dir")
    ids = [r["run_id"] for r in runs]
    if len(set(ids)) != len(ids): raise SystemExit("duplicate run_id(s)")
    out = Path(a.out).resolve()
    pred_dir = Path(a.pred_dir).resolve() if a.pred_dir else out.with_name(out.name + ".local_predictions")
    if a.synthetic is None and (out.is_relative_to(ROOT) or pred_dir.is_relative_to(ROOT)):
        raise SystemExit("real-data output and prediction paths must be outside the repository")
    if a.synthetic is not None:
        df = make_synthetic(a.synthetic, a.data_seed, True)
        file_end = float(df[cfg["data"]["time_col"]].max())
        data_desc = {"synthetic_n": a.synthetic, "data_seed": a.data_seed}
    elif a.ieee_dir:
        df, file_end = data.load_ieee(a.ieee_dir, a.max_rows)
        data_desc = {"path": a.ieee_dir, "n_rows": len(df), "max_rows": a.max_rows, "file_end_scope": "subset" if a.max_rows else "labeled_file"}
    else:
        p = Path(a.data)
        if p.name in ("test_transaction.csv", "test_identity.csv"): raise SystemExit("public test files are forbidden")
        df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p)
        file_end = float(df[cfg["data"]["time_col"]].max())
        data_desc = {"path": str(p), "n_rows": len(df)}
    out.mkdir(parents=True, exist_ok=False)
    pred_dir.mkdir(parents=True, exist_ok=False)
    results, failures, preds = [], [], {}
    for r in runs:
        rid = r["run_id"]
        started = time.time()
        try:
            if not SAFE_ID.fullmatch(rid): raise ValueError(f"unsafe run_id {rid!r}")
            pred, res = run_one(df, r, cfg, a.backend, grid["lightgbm_params"], a.base_cols.split(","), file_end)
            res["run_seconds"] = round(time.time() - started, 3)
            (out / rid).mkdir()
            (out / rid / "metrics.json").write_text(json.dumps(json_safe(res), indent=2, allow_nan=False) + "\n")
            np.savez(pred_dir / f"{rid}.npz", **pred)
            results.append(res)
            preds[rid] = pred
            print(f"{rid}: {res['run_seconds']:.3f}s recall={res['test_all']['recall']:.4f}", flush=True)
        except Exception as ex:
            failures.append({"run_id": rid, "error": repr(ex), "run_seconds": round(time.time() - started, 3)})
            print(f"{rid}: FAILED {ex!r}", flush=True)
    analysis = paired_analysis(preds, {r["run_id"]: r for r in runs}, cfg, file_end)
    analysis["h_a2"] = cold_start_analysis(df, preds, {r["run_id"]: r for r in runs}, cfg)
    summary = {"grid_version": grid["version"], "grid_frozen": grid["frozen_at_g2"], "runs_sha256": grid.get("runs_sha256"), "backend": a.backend, "data": data_desc, "file_end": file_end, "pred_dir_local_only": str(pred_dir), "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__, "n_ok": len(results), "failures": failures, "rows": [{"run_id": x["run"]["run_id"], "scheme": x["scheme"], "file_end": x["file_end"], "n_complete_test_rows": x["n_complete_test_rows"], "test_all": x["test_all"], "test_complete": x["test_complete"], "run_seconds": x["run_seconds"]} for x in results], **analysis, "replication_f1_threshold": "not implemented"}
    (out / "summary.json").write_text(json.dumps(json_safe(summary), indent=2, allow_nan=False) + "\n")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
