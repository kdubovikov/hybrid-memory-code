"""NLB-30 descriptive extras (NOT frozen, labelled exploratory): label agreement of the two labellers on fr/de replies, language mix of non-following replies,
labeller spot-check sampler (30 replies per arm for reading), per-cell counts.  Usage: python extras.py <results_dir> [spot_out.md]"""
import json, sys, glob, collections, random
from pathlib import Path
import rebuild_prompts as D
rows = []
for f in sorted(glob.glob(sys.argv[1] + "/*_d*_L*_*.jsonl")):
    rows += [json.loads(l) for l in open(f)]
L = [r for r in rows if r["instr"] == "LANG"]
agree = collections.Counter(); mix = collections.defaultdict(collections.Counter)
for r in L:
    for arm, x in r["arms"].items():
        if r["lang"] in ("fr", "de") and arm != "DS":
            agree[(x["labels"]["pub29"] == r["lang"]) == (x["labels"]["h2h"] == r["lang"])] += 1
        if arm != "DS":
            mix[(r["model"], r["L"], arm)][x["labels"]["h2h"] if r["lang"] == "es" else x["labels"]["pub29"] if x["labels"]["pub29"] != "other" else x["labels"]["h2h"]] += 1
print("fr/de: labellers agree on follow/not-follow in", agree[True], "of", sum(agree.values()))
if len(sys.argv) > 2:
    random.seed(20261213); out = []
    by = collections.defaultdict(list)
    for r in L:
        for arm, x in r["arms"].items():
            by[(r["model"], arm)].append((r["cid"], r["lang"], arm, x["follow"], x["labels"], x["text"][:300].replace("\n", " ")))
    for k, v in sorted(by.items()):
        out.append(f"## {k}")
        for s in random.sample(v, min(30, len(v))):
            out.append(f"- {s[0]} lang={s[1]} follow={s[3]} labels={s[4]} :: {s[5]}")
    Path(sys.argv[2]).write_text("\n".join(out))
