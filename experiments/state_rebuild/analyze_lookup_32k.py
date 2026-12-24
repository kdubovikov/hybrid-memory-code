"""NLB-133 secondary EPIC512 analysis: pairs run_lookup_32k.py rows with the main run by cid (same contexts, same FULL / GATE9.1 / SNAP9.1 / TRM9.1 replies) and reports, with analyze_gate_spans's Cell
(cluster bootstrap over document sets / items, 90 % CI, seed 20261225): follow(EPIC512) and GATE9.1 - EPIC512, SNAP9.1 - EPIC512 in the three testable 8K cells; R(EPIC512) and GATE9.1 - EPIC512 on VT.
Labels (descriptive, secondary): EPIC_MATCHES_GATE if |GATE - EPIC| <= 0.05 with CI inside [-0.10, 0.10] in >= 2 of 3 cells; GATE_BEATS_EPIC if GATE - EPIC >= +0.15 with CI lower > 0 in >= 2 of 3;
EPIC_REPAIRS_VT if R(EPIC512) >= 0.97 with CI lower >= 0.93 on VT 32K.   Usage: python analyze_lookup_32k.py <main_results_dir> <epic_results_dir> <out_prefix>"""
import json, sys, glob
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import analyze_gate_spans as AG

main_dir, epic_dir, outp = sys.argv[1:4]
main = {r["cid"]: r for r in AG.load(main_dir)}
ep = AG.load(epic_dir)
rows = []
for e in ep:
    m = main.get(e["cid"])
    if m is None:
        continue
    r = dict(m)
    r["arms"] = dict(m["arms"])
    r["arms"]["EPIC512"] = e["arms"]["EPIC512"]
    rows.append(r)
cells = {}
for r in rows:
    key = (r["model"], r["cell"], r["pos"] if r["cell"] != "R" and r["instr"] == "LANG" else r["instr"], r["L"])
    cells.setdefault(key, []).append(r)
rng = np.random.default_rng(AG.SEED)
res = dict(n_epic_rows=len(ep), n_paired=len(rows), cells={})
match = beat = 0
for key, rs in sorted(cells.items(), key=lambda kv: str(kv[0])):
    c = AG.Cell(rs, rng)
    o = dict(n=c.n, follow={a: c.fol(a) for a in ("FULL", "TR5", "TRM9.1", "GATE9.1", "SNAP9.1", "EPIC512") if a in c.ai}, tokens_epic=float(np.mean([e["tokens"] for e in ep if e["cid"] in {r["cid"] for r in rs}])))
    o["GATE-EPIC"], o["SNAP-EPIC"] = c.diff("GATE9.1", "EPIC512"), c.diff("SNAP9.1", "EPIC512")
    if c.fol("FULL") > 0:
        o["R_EPIC"], o["R_EPIC_ci90"], o["R_GATE"] = c.R("EPIC512"), c.Rci("EPIC512"), c.R("GATE9.1")
    d = o["GATE-EPIC"]
    if key[1] == "L8" and c.fol("FULL") >= 0.7:
        match += abs(d["diff"]) <= 0.05 and d["ci90"][0] >= -0.10 and d["ci90"][1] <= 0.10
        beat += d["diff"] >= 0.15 and d["ci90"][0] > 0
    res["cells"]["|".join(map(str, key))] = o
res["label_8K"] = "EPIC_MATCHES_GATE" if match >= 2 else ("GATE_BEATS_EPIC" if beat >= 2 else "PER_CELL")
for k, o in res["cells"].items():
    if "|R|VT|" in k and "R_EPIC" in o:
        res["label_VT"] = "EPIC_REPAIRS_VT" if o["R_EPIC"] >= 0.97 and o["R_EPIC_ci90"][0] >= 0.93 else "EPIC_DOES_NOT_REPAIR_VT"
Path(outp + "_results.json").write_text(json.dumps(res, indent=1, default=float))
print(json.dumps(res, indent=1, default=float)[:3000])
