"""Path defaults, and the synthetic self-tests that ship with three analyses (known answers, no saved outputs needed)."""
import datetime
import subprocess

import pytest
import sys
from pathlib import Path

from hybridmem import paths

ROOT = Path(__file__).resolve().parents[1]


def test_paths_point_into_the_repository():
    assert paths.REPO == ROOT
    assert paths.DATA.name == "data" and paths.RESULTS.name == "results"


def run(*args):
    return subprocess.run([sys.executable, "-m", *args], cwd=ROOT, capture_output=True, text=True, timeout=600)


def test_passive_decay_estimator_selftest():
    r = run("experiments.identities.passive_decay.analyze", "--selftest")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_orthogonal_edit_selftest():
    pytest.importorskip("torch")  # the self-test builds its synthetic edits with torch
    r = run("experiments.identities.orthogonal_edit.analyze", "selftest")
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]


def test_no_expired_deadline():
    """The original state-rebuild runners stopped at a fixed date; a release runner must not."""
    files = sorted((ROOT / "experiments" / "state_rebuild").glob("run_*.py"))
    found = 0
    for f in files:
        for line in f.read_text().splitlines():
            if line.startswith("DEADLINE ="):
                found += 1
                scope = {"datetime": datetime}
                exec(line, scope)
                assert scope["DEADLINE"] > datetime.datetime.now(datetime.timezone.utc) + datetime.timedelta(days=36500), f.name
    assert found == 15
