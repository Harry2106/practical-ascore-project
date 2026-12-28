"""Fails if data, models or very large files are about to go to GitHub."""
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BLOCKED = {".csv", ".parquet", ".pkl", ".joblib", ".db", ".xlsx"}
MAX_MB = 5


def test_no_data_or_models_in_git():
    r = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True)
    if r.returncode != 0:
        pytest.skip("not a git repository yet")
    files = [ROOT / f for f in r.stdout.split("\0") if f]
    bad = [str(f.relative_to(ROOT)) for f in files
           if f.suffix in BLOCKED or (f.exists() and f.stat().st_size > MAX_MB * 1e6)]
    assert not bad, f"Remove from git with 'git rm --cached': {bad}"
