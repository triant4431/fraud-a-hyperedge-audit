# fraud-a-hyperedge-audit

**Does building transaction hyperedges with future-linked records inflate fraud-detection metrics?**
A leakage audit of multi-key hyperedge construction on the IEEE-CIS Fraud Detection dataset, plus a cold-start analysis.
(IEEE-CIS 사기 탐지 데이터에서 다중 키 하이퍼엣지 구성 시 미래 정보 누수가 성능을 부풀리는지 감사하는 연구 코드.)

## Status (2026-12)
- A beginner-friendly Korean [paper draft](docs/PAPER-DRAFT-20261203.md) is ready for researcher review; its interpretation remains unapproved.
- The 91-run real-data experiment is complete; see the [aggregate results](docs/G2-results-20261202.md). Tests and the grid smoke run use generated data (`fraud_a.audit.make_synthetic`).
- The technical report is due 2027-02-28. The run grid is frozen at G2 (`configs/grid_g2_frozen.json`, 91 runs).
- See the [progress log](docs/PROGRESS.md) and [roadmap](docs/ROADMAP.md). The roadmap’s infrastructure-experience section is a proposal, not an adopted plan.

## No data included
This repository contains **no Kaggle data**, no derived features, and no row-level predictions. To reproduce on real data:
1. Sign in to Kaggle, open the *IEEE-CIS Fraud Detection* competition, and **accept the competition rules yourself**.
2. Download the data and unzip it into `data/raw/` (git-ignored). Do not redistribute it.
3. Follow `docs/DESKTOP-RUNBOOK.md`.

## Layout
- `configs/experiment.toml` — main time split 60/20/20 and replication split 70/15/15, same-timestamp exclusion, keys, windows, evaluation and decision thresholds.
- `src/fraud_a/`
  - `split.py`, `pit_features.py`, `invariance.py`, `config.py` — time split, point-in-time features, future-data invariance check, config validation.
  - `hyperedges.py` — multi-key neighbor features in `pit` (past-only), `pf` (past+future), or `fo` (future-only) mode; future-exposure rate.
  - `evaluate.py` — AP, threshold at 1% FPR chosen on validation, paired day-block bootstrap, H-A1 decision rule.
  - `coldstart.py` — cold-start masks and difference-in-differences skeleton.
  - `audit.py` — leakage audit, NumPy logistic baseline, synthetic generator.
- `scripts/` — `run_grid.py` (grid runner: `numpy_logreg` smoke or `lightgbm`), `make_grid.py`, `env_report.py`, `data_manifest.py`, `check_tracked.py` (safety check before any push).
- `tests/` — brute-force oracles, invariance, injected-leakage, pairing and safety tests.

## Run
```bash
python -m unittest discover -s tests -v
python3 scripts/validate_grid.py configs/grid_g2_frozen.json
python3 scripts/run_grid.py --dry-run
python scripts/run_grid.py --backend numpy_logreg --synthetic 3000 --out out/smoke   # synthetic smoke
python scripts/check_tracked.py --history                                          # before any push
```

## Branches
- `main` — code, docs, configs, tests.
- `results` — allowlisted aggregate results only (`results/<RUN_ID>/summary.json`, `*/metrics.json`, manifests). See the runbook §6.

## License
No license has been chosen yet; all rights reserved until one is added.
