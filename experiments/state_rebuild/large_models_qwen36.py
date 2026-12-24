"""NLB-80 POST-HOC extension (not in the frozen set): registers the model key q36d = Qwen3.6-27B (local copy) on top of the frozen large_models / rebuild_prompts, without editing either."""
import sys
from pathlib import Path
import large_models as SM
import rebuild_prompts as D
SM.LOCAL["q36d"] = SM.SCR + "/models/Qwen3.6-27B"
D.MODELS["q36d"] = SM.LOCAL["q36d"]
SM.PARAMS_B["q36d"] = 27.0
if "q36d" not in SM.ALL_KEYS:
    SM.ALL_KEYS.append("q36d")
