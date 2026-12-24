"""Two analyses re-run on the shipped per-item outputs reproduce the shipped analysis files byte for byte."""
import hashlib
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def md5(p):
    return hashlib.md5(Path(p).read_bytes()).hexdigest()


def test_raw_margins_table(tmp_path):
    shipped = ROOT / "results" / "amplitude_and_conv_checks" / "rawtab.json"
    subprocess.run([sys.executable, "-m", "experiments.ladders.amplitude_and_conv_checks.raw_margins_table", "--out", str(tmp_path),
                    "--md", str(tmp_path / "T11.md")], check=True, cwd=ROOT, capture_output=True)
    assert md5(tmp_path / "rawtab.json") == md5(shipped)


def test_generation_patching_scores(tmp_path):
    src = ROOT / "results" / "generation_patching"
    work = tmp_path / "generation_patching"
    shutil.copytree(src, work)
    (work / "an_h2h.json").unlink()
    subprocess.run([sys.executable, "-m", "experiments.open_weight.generation_patching.analyze", "score", str(work), "q4_chat", "q9_chat", "olmo_sft"],
                   check=True, cwd=ROOT, capture_output=True)
    assert md5(work / "an_h2h.json") == md5(src / "an_h2h.json")
