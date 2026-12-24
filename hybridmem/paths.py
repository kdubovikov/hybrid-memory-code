"""Where the code finds inputs and writes outputs.  No absolute paths are hard-coded anywhere else.

Scripts are meant to be run from the repository root (relative defaults such as "results/<experiment>" assume this).
Override any root with an environment variable:

  HYBRIDMEM_RESULTS   saved outputs (default: <repo>/results)
  HYBRIDMEM_DATA      prompt resources (default: <repo>/data)
  HYBRIDMEM_SCRATCH   large local files: locally downloaded model folders (<scratch>/models/<name>), the RULER checkout
                      (<scratch>/ruler); default: <repo>/work
  REBUILD_RUN_DIR     the run folder of a state-rebuild run (Section 5.1): its prompts (items*/), raw rows and analysis;
                      default: results/state_rebuild/tail_replay.  Set it per run, see experiments/state_rebuild/README.md
  HF_HUB_CACHE / HF_HOME   the Hugging Face cache (standard variables)
"""
import os
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PACKAGE = REPO / "hybridmem"
RESULTS = Path(os.environ.get("HYBRIDMEM_RESULTS", REPO / "results"))
DATA = Path(os.environ.get("HYBRIDMEM_DATA", REPO / "data"))
SCRATCH = Path(os.environ.get("HYBRIDMEM_SCRATCH", REPO / "work"))
REBUILD_RUN = Path(os.environ.get("REBUILD_RUN_DIR", "results/state_rebuild/tail_replay"))
HF_HUB = Path(os.environ.get("HF_HUB_CACHE") or Path(os.environ.get("HF_HOME", Path.home() / ".cache" / "huggingface")) / "hub")
