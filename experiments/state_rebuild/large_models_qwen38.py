"""NLB-132: model keys for the relay study, registered on top of the frozen large_models / rebuild_prompts (nothing edited).
q36d = Qwen3.6-27B (as NLB-80 post-hoc), q38d = Qwen3.8-27B (new, local copy).
PREC = precision per model, as in NLB-30 / NLB-80 / NLB-80R (fp32 for 4B and 9B, bf16 for the large models).  Cluster only."""
from hybridmem import paths
import os, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models as SM            # noqa: E402
import large_models_qwen36              # noqa: E402,F401  (registers q36d)
import rebuild_prompts as D                # noqa: E402

SM.LOCAL["q38d"] = SM.SCR + "/models/qwen38-bench/Qwen3.8-27B"
D.MODELS["q38d"] = SM.LOCAL["q38d"]
SM.PARAMS_B["q38d"] = 27.0
if "q38d" not in SM.ALL_KEYS:
    SM.ALL_KEYS.append("q38d")
PREC = {"q4b": "fp32", "q9b": "fp32", "q27b": "bf16", "q36d": "bf16", "q35m": "bf16", "q38d": "bf16"}
RELAY_LUSTRE = "results/state_rebuild/qwen38_and_masking"
RELAY_HOME = str(paths.REBUILD_RUN)
REP4_ITEMS = os.path.expanduser("results/state_rebuild/tail_replay_draw4/items_rep4")     # frozen draw-4 token tables at 30K (q27b, q35m, q36d), read only
