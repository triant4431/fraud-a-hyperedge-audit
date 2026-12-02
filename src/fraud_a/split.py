"""Time-ordered train/valid/test split. Boundaries are timestamps; rows sharing a
boundary timestamp all go to the later split so no timestamp straddles two splits."""
from __future__ import annotations

import pandas as pd

SPLITS = {"main": (0.6, 0.2), "replication": (0.7, 0.15)}


def scheme_boundaries(times: pd.Series, scheme: str) -> tuple[float, float]:
    """Return timestamp boundaries for a named split scheme."""
    try:
        fractions = SPLITS[scheme]
    except KeyError as exc:
        raise ValueError(f"unknown split scheme: {scheme}") from exc
    return time_boundaries(times, *fractions)


def time_boundaries(times: pd.Series, train_frac: float, valid_frac: float) -> tuple[float, float]:
    t = times.sort_values(kind="mergesort").to_numpy()
    n = len(t)
    t1 = t[int(n * train_frac)]
    t2 = t[int(n * (train_frac + valid_frac))]
    return float(t1), float(t2)


def assign_split(times: pd.Series, t1: float, t2: float) -> pd.Series:
    out = pd.Series("test", index=times.index, dtype="object")
    out[times < t2] = "valid"
    out[times < t1] = "train"
    return out
