"""NLB-80 POST-HOC supplement (not registered, not frozen): K128 R and DS donor share computed on the rows that actually carry those arms (NLB-30's draw-3 rows have no K128 / DS arm, so the frozen
analyze_tail_replay_pooled.py reports n/a / skips them when draws are pooled).  Same labellers (rebuild_prompts), same bootstrap rule (2,000 resamples over contexts, seed 20261216).  Usage: python posthoc_tables.py <out_json>"""
from hybridmem import paths
import json, sys, glob
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import large_models as SM
import rebuild_prompts as D
SCR = "results/state_rebuild/"
code = {}
for root in [paths.REBUILD_RUN / "items_scale", paths.REBUILD_RUN / "items_scale3", paths.REBUILD_RUN / "items", paths.REBUILD_RUN / "items_rep3"]:
    for p in sorted(root.glob("*/items.json")):
        for c in json.load(open(p))["contexts"]:
            code[c["cid"]] = c["code"]
rows = {}
for d, models in ((SCR + "tail_replay_large/results", set(SM.ALL_KEYS)), (SCR + "tail_replay/results", {"q4b", "q9b"}), (SCR + "tail_replay_draw3/results", {"q4b", "q9b"})):
    for f in sorted(glob.glob(d + "/*_d*_L*_LANG.jsonl")):
        for l in open(f):
            r = json.loads(l)
            if r["model"] in models:
                rows[r["cid"]] = r
rng = np.random.default_rng(20261216)
out = {}
for mk in ("q4b", "q9b", "q27b", "q35m"):
    for L in D.DISTANCES:
        rs = sorted([r for r in rows.values() if r["model"] == mk and r["L"] == L], key=lambda r: r["cid"])
        cell = {}
        sub = [r for r in rs if "K128" in r["arms"]]
        if sub:
            ff = np.array([D.follow("LANG", r["lang"], None, r["arms"]["FULL"]["text"], r["arms"]["FULL"]["hit_eos"]) for r in sub], float)
            fa = np.array([D.follow("LANG", r["lang"], None, r["arms"]["K128"]["text"], r["arms"]["K128"]["hit_eos"]) for r in sub], float)
            Rb = [fa[i].mean() / ff[i].mean() for i in (rng.integers(0, len(sub), len(sub)) for _ in range(2000)) if ff[i].mean() > 0]
            cell["K128_R"] = [float(fa.mean() / ff.mean()), float(np.percentile(Rb, 5)), float(np.percentile(Rb, 95)), len(sub)]
        sub = [r for r in rs if "DS" in r["arms"]]
        if sub:
            cell["DS_donor_share"] = [float(np.mean([D.lang_is(r["arms"]["DS"]["text"], r["arms"]["DS"]["donor"]) for r in sub])), len(sub)]
        if cell:
            out[f"{mk}|{L}"] = cell
Path(sys.argv[1]).write_text(json.dumps(out, indent=1))
for k, v in out.items():
    print(k, {a: [round(x, 2) for x in b] for a, b in v.items()})
