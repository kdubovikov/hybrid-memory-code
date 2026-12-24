"""NLB-133R fresh-draw item builder: NLB-133's frozen gate_spans_prompts.py (sha256 identical to d8ba2e87) with ONLY the two draw seeds replaced by 20261215.
Usage (cluster, from results/state_rebuild/gate_spans_draw2): python code/gate_spans_prompts_draw2.py l8 q4b | l8 q9b | s30 q9b | s30 q35m   -> items_gf/<name>/{items.json,tokens.npz} under results/state_rebuild/gate_spans_draw2."""
from hybridmem import paths
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import gate_spans_prompts as GD   # noqa: E402  (frozen, unchanged)

GD.SEED_L8 = 20261215
GD.SEED_S30 = 20261215
assert GD.ROOT == paths.REBUILD_RUN and "gate_spans_draw2" in str(GD.OUT), GD.OUT     # items must land in the NEW directory, never in NLB-133's

if __name__ == "__main__":
    k, mk = sys.argv[1], sys.argv[2]
    if k == "l8":
        a, m = GD.build_l8(mk)
    elif k == "s30":
        a, m = GD.build_s30(mk)
    else:
        raise SystemExit("only l8 / s30")
    GD.save(f"{k}_{mk}", a, m)
