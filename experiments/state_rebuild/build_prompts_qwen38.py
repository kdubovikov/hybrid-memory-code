"""NLB-132 item build: draw-4 token tables (seed 20261217, the 16 frozen NLB-80R questions) at the requested distances, rendered by the FROZEN rebuild_prompts_draw4.build with the model's own tokenizer (tokenizer only, no model).
NLB-80R built draw 4 at 30K only, so the 8K cells are new renders of the same builder (same seed, same questions, L = 8000); 30K for q27b / q36d / q35m is NOT rebuilt (the frozen NLB-80R tables are read).
Usage: python build_prompts_qwen38.py <model_key> <L1,L2,...>      (writes items_relay/<model_key>/{items.json,tokens_d4.npz})"""
from hybridmem import paths
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models_qwen38 as RM            # noqa: F401  (adds q36d, q38d keys)
import large_models as SM
import rebuild_prompts as D
import rebuild_prompts_draw4 as R4
mk = sys.argv[1]
Ls = [int(x) for x in sys.argv[2].split(",")]
if mk in SM.LOCAL:
    SM.SHIM = RM.RELAY_LUSTRE + "/hubshim/"
    D.HUB = SM.SHIM
    D.MODELS[mk] = SM.make_shim(mk)
R4.build(mk, Ls, paths.REBUILD_RUN / "items_relay" / mk)
print("done", mk, Ls)
