"""Checksum, verify and make a completed external run read-only."""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FROZEN = Path('/workspace/research/hyperedge/runs/g2-91-lgbm-20261202')
DATA = Path('/workspace/research/hyperedge/data')


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''): h.update(chunk)
    return h.hexdigest()


def freeze(path):
    path = Path(path)
    if path.is_symlink(): raise ValueError('symlinks are not allowed')
    path = path.resolve()
    forbidden = (ROOT, FROZEN, FROZEN.with_name(FROZEN.name + '.local_predictions'), DATA)
    if any(path == p or path.is_relative_to(p) or p.is_relative_to(path) for p in forbidden):
        raise ValueError('refusing protected directory or its ancestor')
    if not path.is_dir(): raise ValueError('run directory must exist')
    entries = list(path.rglob('*'))
    if any(p.is_symlink() for p in entries): raise ValueError('symlinks are not allowed')
    if any(p.is_file() and p.stat().st_nlink > 1 for p in entries): raise ValueError('hard links are not allowed')
    if any('\n' in str(p.relative_to(path)) or '\\' in str(p.relative_to(path)) for p in entries):
        raise ValueError('newlines and backslashes in names are not allowed')
    manifest = path / 'SHA256SUMS'
    if manifest.exists(): raise ValueError('SHA256SUMS already exists')
    files = sorted(p for p in entries if p.is_file())
    records = [(digest(p), p) for p in files]
    manifest.write_text(''.join(f'{h}  {p.relative_to(path).as_posix()}\n' for h, p in records))
    lines = manifest.read_text().splitlines()
    if len(lines) != len(files): raise ValueError('checksum verification failed')
    for line in lines:
        expected, name = line.split('  ', 1)
        if digest(path / name) != expected: raise ValueError('checksum verification failed')
    for p in files + [manifest]: p.chmod(p.stat().st_mode & ~0o222)
    for p in sorted((p for p in entries if p.is_dir()), key=lambda p: len(p.parts), reverse=True): p.chmod(p.stat().st_mode & ~0o222)
    path.chmod(path.stat().st_mode & ~0o222)


if __name__ == '__main__':
    if len(sys.argv) != 2: raise SystemExit('usage: freeze_run.py <run-dir>')
    freeze(sys.argv[1])
