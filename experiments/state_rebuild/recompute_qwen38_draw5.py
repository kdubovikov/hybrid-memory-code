"""[NLB-132R port: d5 names, r5 dirs, probe block dropped, independent bootstrap CI added]  NLB-132 independent recomputation of the decision-relevant aggregates (post-run, not frozen): reads the raw jsonl rows directly (no import of analyze_qwen38_and_masking.py), recomputes follow flags from the stored text with the frozen labellers,
and prints point estimates R(arm) = follow(arm)/follow(FULL) for step B / step C cells and the probe signal from the stored per-sample probabilities; compares with analysis JSON.  Usage: python recompute_independent.py <analysis.json> <res_dir>"""
import json, sys, glob
from pathlib import Path
import numpy as np
import large_models_qwen38   # noqa
import rebuild_prompts as D
an = json.load(open(sys.argv[1])); RES = Path(sys.argv[2])
code = {}
for root in [Path("results/state_rebuild/qwen38_draw5/items_r5")]:
    for p in root.glob("*/items.json"):
        for c in json.load(open(p))["contexts"]:
            code[c["cid"]] = c["code"]
def cell(pattern):
    rows = {}
    for f in glob.glob(pattern):
        for l in open(f):
            r = json.loads(l); rows[r["cid"]] = r
    return list(rows.values())
def fl(rows, arm):
    return np.array([D.follow(r["instr"], r["lang"], code.get(r["cid"]), r["arms"][arm]["text"], r["arms"][arm]["hit_eos"]) for r in rows], float)
out, bad = {}, 0
for mk in ("q27b", "q36d"):
    for instr in ("LANG", "KEY"):
        rows = [r for r in cell(str(RES / "results_mask" / f"{mk}_d5_L30000_mask_*.jsonl")) if r["instr"] == instr]
        if not rows: continue
        f = {a: fl(rows, a) for a in rows[0]["arms"]}
        for a in f:
            if a == "FULL": continue
            R = f[a].mean() / f["FULL"].mean()
            ref = an["step_B"][mk][instr]["arms"][a]["R"]
            out[f"B {mk} {instr} {a}"] = (round(float(R), 4), round(ref, 4)); bad += abs(R - ref) > 1e-9
for mk in ("q38d",):
    for L in (8000, 30000):
        for instr in ("LANG", "KEY"):
            rows = cell(str(RES / "results_c" / f"{mk}_d5_L{L}_{instr}.jsonl"))
            if not rows: continue
            f = {a: fl(rows, a) for a in rows[0]["arms"]}
            for a in f:
                if a == "FULL": continue
                R = f[a].mean() / f["FULL"].mean(); ref = an["step_C"][mk][f"{L}|{instr}"]["arms"][a]["R"]
                out[f"C {mk} {L} {instr} {a}"] = (round(float(R), 4), round(ref, 4)); bad += abs(R - ref) > 1e-9
# independent bootstrap CI (own implementation, 4000 resamples over contexts, seed 7) of the two decision quantities; must agree with the analysis CI to within 0.03
rng = np.random.default_rng(7)
def ci(num, den):
    n = len(num); ix = rng.integers(0, n, (4000, n)); r = num[ix].mean(1) / np.maximum(den[ix].mean(1), 1e-9)
    return np.percentile(r, 5), np.percentile(r, 95)
for mk in ("q27b", "q36d"):
    rows = [r for r in cell(str(RES / "results_mask" / f"{mk}_d5_L30000_mask_*.jsonl")) if r["instr"] == "LANG"]
    if rows:
        lo, hi = ci(fl(rows, "TR5-DM"), fl(rows, "FULL")); ref = an["step_B"][mk]["LANG"]["arms"]["TR5-DM"]["ci90"]
        out[f"CI B {mk} TR5-DM"] = ([round(float(lo), 3), round(float(hi), 3)], [round(ref[0], 3), round(ref[1], 3)]); bad += (abs(lo - ref[0]) > 0.03) + (abs(hi - ref[1]) > 0.03)
rows = cell(str(RES / "results_c" / "q38d_d5_L30000_LANG.jsonl"))
if rows:
    lo, hi = ci(fl(rows, "TR5"), fl(rows, "FULL")); ref = an["step_C"]["q38d"]["30000|LANG"]["arms"]["TR5"]["ci90"]
    out["CI C q38d 30000 TR5"] = ([round(float(lo), 3), round(float(hi), 3)], [round(ref[0], 3), round(ref[1], 3)]); bad += (abs(lo - ref[0]) > 0.03) + (abs(hi - ref[1]) > 0.03)
print(json.dumps(out, indent=1)); print("MISMATCHES", int(bad))
