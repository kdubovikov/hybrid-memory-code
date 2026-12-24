"""The paper's tables are regenerated from the shipped outputs: T1-T8 (make_tables.py) and T14-T17 (make_rebuild_tables.py).
tests/expected_tables holds T1-T8 as generated for the paper, and T14-T17 as checked cell by cell against the paper's LaTeX."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def strip(text):
    return [l for l in text.splitlines() if not l.startswith("<!-- sources:")]


REBUILD = ("T14", "T15", "T16", "T17")


@pytest.mark.parametrize("script, rebuild, count", [("make_tables.py", False, 8), ("make_rebuild_tables.py", True, 4)])
def test_tables_match_paper(tmp_path, script, rebuild, count):
    subprocess.run([sys.executable, str(ROOT / "scripts" / script), "--out", str(tmp_path)], check=True, cwd=ROOT)
    expected = [e for e in sorted((ROOT / "tests" / "expected_tables").glob("T*.md")) if e.name.startswith(REBUILD) == rebuild]
    assert len(expected) == count
    for e in expected:
        got = tmp_path / e.name
        assert got.exists(), e.name
        assert strip(got.read_text()) == strip(e.read_text()), e.name
