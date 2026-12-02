"""Locked key sets and complete-window eligibility."""
import numpy as np
import pandas as pd

MAIN_KEYS = ("card1", "card1+addr1", "addr1", "P_emaildomain", "DeviceInfo")
MAIN_MULTIKEY_COLUMNS = ("card1", "addr1", "P_emaildomain", "DeviceInfo")
REPLICATION_KEYS = ("card1", "addr1", "P_emaildomain", "R_emaildomain", "DeviceInfo", "card1+addr1")
MAIN_COMPARISON = ("card1", "DeviceInfo")


def add_composite_keys(df):
    """Build collision-free composite values, retaining missing components as missing."""
    out = df.copy()
    def encode(value):
        # Numeric equality should agree for integer and floating representations.
        if isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(value, (bool, np.bool_)):
            return ("number", str(int(value)) if value == int(value) else repr(float(value)))
        return (type(value).__name__, str(value))
    values = [repr((encode(a), encode(b))) if pd.notna(a) and pd.notna(b) else np.nan
              for a, b in zip(out["card1"], out["addr1"])]
    out["card1+addr1"] = values
    return out


def validate_keys(keys, scheme):
    allowed = {"main": MAIN_KEYS, "replication": REPLICATION_KEYS}
    if scheme not in allowed:
        raise ValueError(f"unknown key scheme: {scheme}")
    invalid = set(keys) - set(allowed[scheme])
    if invalid:
        raise ValueError(f"invalid {scheme} keys: {sorted(invalid)}")


def complete_window_mask(times, w_max_s, file_end):
    """Use the end of the whole labeled file, not the selected subset."""
    return np.asarray(times) + w_max_s <= file_end
