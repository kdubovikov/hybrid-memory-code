"""NLB-132R item build (draw 5): token tables rendered by rebuild_prompts_draw5.build (a copy of the frozen rebuild_prompts_draw4.build with seed 20261230 and the 16 new questions of rep5_questions.json) with each model's own tokenizer (tokenizer only, no model).
Usage: python build_prompts_draw5.py <model_key> <L1,L2,...>      (writes items_r5/<model_key>/{items.json,tokens_d5.npz})"""
from hybridmem import paths
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import large_models_qwen38 as RM            # noqa: F401  (adds q36d, q38d keys)
import large_models as SM
import rebuild_prompts as D
import rebuild_prompts_draw5 as R5
mk = sys.argv[1]
Ls = [int(x) for x in sys.argv[2].split(",")]
if mk in SM.LOCAL:
    SM.SHIM = "results/state_rebuild/qwen38_draw5/hubshim/"
    D.HUB = SM.SHIM
    D.MODELS[mk] = SM.make_shim(mk)
R5.build(mk, Ls, paths.REBUILD_RUN / "items_r5" / mk)
print("done", mk, Ls)
