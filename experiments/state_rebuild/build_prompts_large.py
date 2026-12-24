"""NLB-80 item build: renders NLB-30's frozen items (draws 1, 2 by rebuild_prompts.build; draw 3 by rebuild_prompts_draw3.build with the 4 distances) with the tokenizer of each scale model.
Frozen builders are called unchanged; only model keys / hub shim are new.  Tokenizer-only (no model).  Usage: python build_prompts_large.py <model_key> [--tokens-only-check]
Writes items_scale/<key>/{items.json,tokens_d1,tokens_d2}.npz (draws 1-2) and items_scale3/<key>/{items.json,tokens_d3.npz} (draw 3)."""
from hybridmem import paths
import sys, json, hashlib
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models as SM
import rebuild_prompts as D
import rebuild_prompts_draw3 as R3
mk = sys.argv[1]
ROOT = paths.REBUILD_RUN
if mk in SM.LOCAL:
    D.HUB = SM.SHIM
    D.MODELS[mk] = SM.make_shim(mk)
D.build(mk, ROOT / "items_scale" / mk)
R3.build(mk, D.DISTANCES, ROOT / "items_scale3" / mk)
print("done", mk)
