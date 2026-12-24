"""NLB-133R: render analysis/gfr_results.json as markdown tables (analysis/tables_gfr.md).  Usage: python table_gate_spans_draw2.py <prefix>   (reads <prefix>_results.json, writes <prefix>_tables.md)"""
import json, sys
p = sys.argv[1]
R = json.load(open(p + "_results.json"))
f = lambda x: "n/a" if x is None else f"{x:.3f}"
sg = lambda d: f"{d['diff']:+.3f} [{d['ci90'][0]:+.3f}, {d['ci90'][1]:+.3f}]"
out = ["## Primary: GATE - SNAP at 9.1 %, fresh draw (seed 20261215)", "",
       f"class = **{R['class']}** ({R['n_holds']} of {R['n_testable']} testable cells hold; Holm over testable cells, one-sided alpha 0.05)", "",
       "| cell | n | FULL | TRM 9.1 | SNAP 9.1 | GATE 9.1 | GATE - SNAP (90 % CI, sets) | 90 % CI (contexts) | p (one-sided) | Holm p | holds |", "|---|---|---|---|---|---|---|---|---|---|---|"]
for nm, o in R["primary"].items():
    c = R["cells"][nm]
    out.append(f"| {nm} | {c['n']} | {f(o['FULL'])} | {f(o['TRM'])} | {f(o['SNAP'])} | **{f(o['GATE'])}** | {o['diff']:+.3f} [{o['ci90'][0]:+.3f}, {o['ci90'][1]:+.3f}] | [{o['ci90_ctx'][0]:+.3f}, {o['ci90_ctx'][1]:+.3f}] | {o['p']:.4f} | {f(o['holm_p'])} | {'yes' if o['holds'] else ('excluded (FULL<0.7)' if not o['testable'] else 'no')} |")
out += ["", "## All paired differences (follow rate, 90 % CI resampling document sets)", "", "| cell | contrast | diff [90 % CI] | p one-sided |", "|---|---|---|---|"]
for nm, c in R["cells"].items():
    for k, d in c.get("diffs", {}).items():
        out.append(f"| {nm} | {k} | {sg(d)} | {d['p']:.4f} |")
out += ["", "## Follow rates by arm", "", "| cell | " + " | ".join(["FULL", "TR5", "TRM6.5", "SNAP6.5", "GATE6.5", "TRM9.1", "SNAP9.1", "GATE9.1"]) + " |", "|---|" + "---|" * 8]
for nm, c in R["cells"].items():
    if c.get("follow"):
        out.append(f"| {nm} | " + " | ".join(f(c["follow"].get(a)) for a in ["FULL", "TR5", "TRM6.5", "SNAP6.5", "GATE6.5", "TRM9.1", "SNAP9.1", "GATE9.1"]) + " |")
out += ["", "## Instruction-token coverage (mean fraction of the instruction's tokens replayed) and GATE/SNAP window overlap", "", "| cell | SNAP9.1 | GATE9.1 | TRM9.1 | window overlap GATE-SNAP |", "|---|---|---|---|---|"]
for nm, c in R["cells"].items():
    cv = c.get("cover", {})
    if cv:
        out.append(f"| {nm} | " + " | ".join(f(cv.get(a, {}).get("mean")) for a in ["SNAP9.1", "GATE9.1", "TRM9.1"]) + f" | {f(c.get('overlap_gate_snap91'))} |")
if R.get("secondary", {}).get("pooled_with_NLB133"):
    out += ["", "## Pooled with NLB-133's draw (descriptive; 64 document sets per cell)", "", "| cell | n new + old | FULL | SNAP | GATE | GATE - SNAP [90 % CI] |", "|---|---|---|---|---|---|"]
    for nm, o in R["secondary"]["pooled_with_NLB133"].items():
        out.append(f"| {nm} | {o['n_new']} + {o['n_old']} | {f(o['FULL'])} | {f(o['SNAP'])} | {f(o['GATE'])} | {sg(o['diff'])} |")
out += ["", "## Independent pure-python recompute of the primary differences", "", "| cell | diff matches | p (numpy Cell) vs p (python bootstrap) |", "|---|---|---|"]
for nm, o in R["independent_recompute"].items():
    out.append(f"| {nm} | {o['diff_match']} | {R['primary'][nm]['p']:.4f} vs {o['p']:.4f} |")
open(p + "_tables.md", "w").write("\n".join(out) + "\n")
print("\n".join(out))
