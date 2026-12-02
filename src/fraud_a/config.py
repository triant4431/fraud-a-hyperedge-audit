"""Load and validate the experiment TOML (stdlib only)."""
from __future__ import annotations

import tomllib
from pathlib import Path


def load_config(path: str | Path) -> dict:
    with open(path, "rb") as fh:
        cfg = tomllib.load(fh)
    s = cfg["split"]
    if not (0 < s["train_frac"] < 1 and 0 < s["valid_frac"] < 1 and s["train_frac"] + s["valid_frac"] < 1):
        raise ValueError("split fractions must be in (0,1) and sum to < 1")
    r = s["replication"]
    if not (0 < r["train_frac"] < 1 and 0 < r["valid_frac"] < 1 and r["train_frac"] + r["valid_frac"] < 1):
        raise ValueError("replication split fractions must be in (0,1) and sum to < 1")
    if s.get("same_time_rule") != "exclude":
        raise ValueError("only same_time_rule='exclude' is supported")
    if cfg["data"].get("use_public_test"):
        raise ValueError("public test set has no labels and must not be used")
    d = cfg["data"]
    if d["label_col"] in (d["time_col"], d["amount_col"]):
        raise ValueError("label column must not alias time_col or amount_col")
    if any(w <= 0 for w in cfg["windows"]["seconds"]):
        raise ValueError("windows must be positive seconds")
    return cfg
