"""Pre-push safety check (no git hooks needed). Run before every commit/push:

    python scripts/check_tracked.py          # checks tracked + staged files
    python scripts/check_tracked.py --history  # also scans every blob in history

Fails (exit 1) if a file is outside the allowlist, larger than the size limit,
or contains a secret-looking string. Only code, docs, configs, tests and
allowlisted aggregate result JSON (results/<RUN_ID>/...) may be tracked.
"""
from __future__ import annotations

import fnmatch
import re
import subprocess
import sys

MAX_BYTES = 512 * 1024
ALLOW = [
    ".gitignore", "README.md", "LICENSE",
    "src/fraud_a/*.py", "tests/*.py", "scripts/*.py", "scripts/*.sh",
    "docs/*.md", "configs/*.toml", "configs/*.json", "env/*.txt", "env/*.md",
    # results branch: aggregate metrics only (no row-level outputs)
    "results/README.md", "results/*/summary.json", "results/*/manifest.json",
    "results/*/env_report.json", "results/*/data_manifest.json", "results/*/*/metrics.json",
]
SECRET = re.compile(
    rb"(gh[pousr]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}"
    rb"|-----BEGIN [A-Z ]*PRIVATE KEY|xox[abprs]-[A-Za-z0-9-]{10,}|AIza[0-9A-Za-z_-]{30,}"
    rb"|\"key\"\s*:\s*\"[0-9a-f]{32}\"|KAGGLE_KEY\s*=\s*\S+)")


def git(*args):
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def check(path, data):
    errs = []
    if not any(fnmatch.fnmatchcase(path, pat) for pat in ALLOW):
        errs.append("not in allowlist")
    if len(data) > MAX_BYTES:
        errs.append(f"too large ({len(data)} bytes)")
    m = SECRET.search(data)
    if m:
        errs.append(f"secret-like pattern at byte {m.start()}")
    return errs


def main():
    bad = []
    paths = set(git("ls-files", "-z").decode().split("\0")) | set(
        git("diff", "--cached", "--name-only", "-z").decode().split("\0"))
    for p in sorted(x for x in paths if x):
        try:
            data = git("show", f":{p}")
        except subprocess.CalledProcessError:
            continue  # staged deletion
        bad += [f"{p}: {e}" for e in check(p, data)]
    if "--history" in sys.argv:
        for line in git("rev-list", "--objects", "--all").decode().splitlines():
            parts = line.split(" ", 1)
            if len(parts) < 2 or git("cat-file", "-t", parts[0]).strip() != b"blob":
                continue
            bad += [f"history {parts[1]} ({parts[0][:8]}): {e}" for e in check(parts[1], git("cat-file", "-p", parts[0]))]
    for b in sorted(set(bad)):
        print("FAIL", b)
    print("OK" if not bad else f"{len(set(bad))} problem(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
