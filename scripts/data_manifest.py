"""Run on the machine that holds the raw IEEE-CIS files. Prints JSON metadata only:
file names, sizes, SHA-256, row counts, column names, time-column range, label counts.
No raw rows are printed. Only this JSON is copied to the box (per DECISIONS-W1.md).
Usage: python scripts/data_manifest.py <data_dir>"""
import csv
import hashlib
import json
import sys
from pathlib import Path


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main(d):
    out = []
    for p in sorted(Path(d).glob("*.csv")):
        rows, cols, tmin, tmax, labels = 0, [], None, None, {}
        with open(p, newline="", encoding="utf-8") as fh:
            r = csv.reader(fh)
            cols = next(r)
            ti = cols.index("TransactionDT") if "TransactionDT" in cols else None
            li = cols.index("isFraud") if "isFraud" in cols else None
            for row in r:
                rows += 1
                if ti is not None and row[ti]:
                    t = float(row[ti]); tmin = t if tmin is None else min(tmin, t); tmax = t if tmax is None else max(tmax, t)
                if li is not None:
                    labels[row[li]] = labels.get(row[li], 0) + 1
        out.append({"file": p.name, "bytes": p.stat().st_size, "sha256": sha256(p), "rows": rows,
                    "n_cols": len(cols), "columns": cols, "time_min": tmin, "time_max": tmax, "label_counts": labels})
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main(sys.argv[1])
