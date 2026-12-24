"""NLB-80 replication item build (draw 4, L = 30K): renders the draw-4 items with the tokenizer of each model (q27b, q35m, q36d).  Frozen builders called unchanged (via rebuild_prompts_draw4);
local model dirs through a local model folder (build time only).  Tokenizer only (no model).  Usage: python build_prompts_draw4.py <model_key>"""
from hybridmem import paths
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models as SM
import large_models_qwen36   # noqa: F401  (registers q36d = Qwen3.6-27B, copied unchanged from NLB-80's post-hoc extension)
import rebuild_prompts as D
import rebuild_prompts_draw4 as R4
mk = sys.argv[1]
SM.SHIM = "results/state_rebuild/tail_replay_draw4/hubshim/"
D.HUB = SM.SHIM
D.MODELS[mk] = SM.make_shim(mk)
R4.build(mk, [30000], paths.REBUILD_RUN / "items_rep4" / mk)
print("done", mk)
