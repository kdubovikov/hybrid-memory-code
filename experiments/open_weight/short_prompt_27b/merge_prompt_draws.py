"""Write one prompt folder per model with draws 1-3, as run_tail_replay_large.py reads them (draw 3 is stored apart).
  python -m experiments.open_weight.short_prompt_27b.merge_prompt_draws results/state_rebuild/tail_replay_large work/items_1k q27b q36d q35m"""
import json, sys
from pathlib import Path
src, out = Path(sys.argv[1]), Path(sys.argv[2])
for k in sys.argv[3:]:
    a, b = (json.load(open(src / d / k / "items.json")) for d in ("items_scale", "items_scale3"))
    c12, c3 = a["contexts"], b["contexts"]
    assert {c["draw"] for c in c12} == {1, 2} and {c["draw"] for c in c3} == {3}
    a["contexts"] = c12 + c3
    ids = [c["cid"] for c in a["contexts"]]
    assert len(set(ids)) == len(ids)
    n = {d: sum(c["draw"] == d and c["L"] == 1000 and c["instr"] == "LANG" for c in a["contexts"]) for d in (1, 2, 3)}
    assert set(n.values()) == {96}, n
    (out / k).mkdir(parents=True, exist_ok=True)
    (out / k / "items.json").write_text(json.dumps(a))
    for d, r in ((1, "items_scale"), (2, "items_scale"), (3, "items_scale3")):
        t = out / k / f"tokens_d{d}.npz"
        if not t.exists():
            t.symlink_to(src / r / k / f"tokens_d{d}.npz")
    print(k, n)
