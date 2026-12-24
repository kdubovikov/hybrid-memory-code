import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))                                   # package imports without installation
sys.path.insert(0, str(ROOT / "experiments" / "state_rebuild"))  # the state-rebuild modules use flat imports
