"""Validate a frozen G2 grid JSON file."""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from fraud_a.grid import validate_grid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('grid', type=Path)
    args = parser.parse_args()
    try:
        grid = json.loads(args.grid.read_text())
    except (OSError, ValueError) as exc:
        print(f'Invalid grid: {exc}', file=sys.stderr)
        return 1
    violations = validate_grid(grid)
    if violations:
        for violation in violations:
            print(violation, file=sys.stderr)
        return 1
    print(f'Valid grid: {len(grid["runs"])} runs; cut sizes 91 -> 76 -> 74 -> 68')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
