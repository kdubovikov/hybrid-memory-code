"""Render markdown tables for the NLB-133 report from <prefix>_results.json (output of analyze_gate_spans.py) and optionally <epic_prefix>_results.json. Presentation only; no new statistics."""
import json, sys
d = json.load(open(sys.argv[1] + "_results.json"))
C = d["cells"]
def f(x): return "—" if x is None else f"{x:.3f}"
def row(name, arms, c):
    return f"| {name} | {c['n']} | " + " | ".join(f(c['follow'].get(a)) for a in arms) + " |"
def table(title, keys, arms, names=None):
    print(f"\n**{title}** (follow rate; n = scored contexts/items)\n")
    print("| cell | n | " + " | ".join(arms) + " |"); print("|---|---|" + "---|" * len(arms))
    for k in keys:
        if k in C: print(row(k, arms, C[k]))
L8 = ["q4b|L8|Pmid|8000", "q4b|L8|Puser1|8000", "q9b|L8|Pmid|8000"]
table("8K multi-turn, matched budget", L8, ["FULL","TR5","TRM9.1","RAND9.1","DECAY9.1","BETA9.1","SNAP9.1","GATE9.1","ROLE5","HT5"])
table("8K share sweep (GATE / SNAP / TRM)", L8, ["GATE5.5","GATE6.5","GATE9.1","GATE15","SNAP5.5","SNAP6.5","SNAP9.1","SNAP15","TRM5.5","TRM6.5","TRM9.1","TRM15"])
print("\n**H133a paired differences GATE9.1 − SNAP9.1 (90% cluster-bootstrap CI over document sets)**\n")
print("| cell | testable | FULL | diff | CI90 | Holm p |\n|---|---|---|---|---|---|")
for k, v in d["verdicts"]["H133a"]["cells"].items():
    print(f"| {k} | {v['testable']} | {f(v['FULL'])} | {v['diff']['diff']:+.3f} | [{v['diff']['ci90'][0]:+.3f}, {v['diff']['ci90'][1]:+.3f}] | {v['holm_p']} |")
print("\n**H133b R = follow(GATE share)/follow(FULL), 90% CI**\n")
print("| share | " + " | ".join(L8[:1] + L8[2:]) + " | meets |\n|---|---|---|---|")
for s, v in d["verdicts"]["H133b"]["shares"].items():
    print(f"| {s}% | " + " | ".join(f"{v['cells'][k]['R']:.3f} [{v['cells'][k]['ci90'][0]:.3f}, {v['cells'][k]['ci90'][1]:.3f}]" for k in L8[:1] + L8[2:]) + f" | {v['meets']} |")
S30 = ["q9b|S30|Psys|30000", "q35m|S30|Psys|30000"]
table("30K single-instruction (secondary)", S30, ["FULL","TR5","TRM6.5","RAND9.1","DECAY9.1","BETA9.1","SNAP6.5","GATE6.5","SNAP9.1","GATE9.1","TRM9.1","HT5"])
print("\n| cell | GATE9.1−SNAP9.1 | GATE6.5−SNAP6.5 | GATE9.1−TRM9.1 | SNAP9.1−TRM9.1 |\n|---|---|---|---|---|")
for k in S30:
    dd = C[k]["diffs"]
    print(f"| {k} | " + " | ".join(f"{dd[x]['diff']:+.3f} [{dd[x]['ci90'][0]:+.3f}, {dd[x]['ci90'][1]:+.3f}]" for x in ["GATE9.1-SNAP9.1","GATE6.5-SNAP6.5","GATE9.1-TRM9.1","SNAP9.1-TRM9.1"]) + " |")
RK = ["q9b|R|VT|16000","q9b|R|VT|32000","q9b|R|MK2|16000","q9b|R|MK2|32000"]
table("RULER (Qwen3.5-9B, 100 items each)", RK, ["FULL","TR5","TRM9.1","RAND9.1","DECAY9.1","BETA9.1","SNAP9.1","GATE9.1"])
print("\n**Instruction-span coverage (fraction of instruction tokens replayed, mean over contexts)**\n")
for k in L8 + S30:
    cv = C[k]["info"].get("cover", {})
    print(f"- {k}: " + ", ".join(f"{a} {v['mean']:.2f}" for a, v in cv.items() if v.get("mean") is not None))
print("\n**H133c verdicts**: " + json.dumps({k: v.get("verdict") for k, v in d["verdicts"]["H133c"].items()}))
if len(sys.argv) > 2:
    e = json.load(open(sys.argv[2] + "_results.json"))
    print("\n**EPIC512 secondary**\n```json\n" + json.dumps(e, indent=1)[:6000] + "\n```")
