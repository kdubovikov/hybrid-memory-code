"""NLB-132 independent recomputation of the decision-relevant aggregates (post-run, not frozen): reads the raw jsonl rows directly (no import of analyze_qwen38_and_masking.py), recomputes follow flags from the stored text with the frozen labellers,
and prints point estimates R(arm) = follow(arm)/follow(FULL) for step B / step C cells and the probe signal from the stored per-sample probabilities; compares with analysis JSON.  Usage: python recompute_qwen38_and_masking.py <analysis.json> <res_dir>"""
import json, sys, glob
from pathlib import Path
import numpy as np
import large_models_qwen38   # noqa
import rebuild_prompts as D
an = json.load(open(sys.argv[1])); RES = Path(sys.argv[2])
code = {}
for root in (Path("results/state_rebuild/tail_replay_draw4/items_rep4"), Path("results/state_rebuild/qwen38_and_masking/items_relay")):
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
        rows = [r for r in cell(str(RES / "results_mask" / f"{mk}_d4_L30000_mask_*.jsonl")) if r["instr"] == instr]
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
            rows = cell(str(RES / "results_c" / f"{mk}_d4_L{L}_{instr}.jsonl"))
            if not rows: continue
            f = {a: fl(rows, a) for a in rows[0]["arms"]}
            for a in f:
                if a == "FULL": continue
                R = f[a].mean() / f["FULL"].mean(); ref = an["step_C"][mk][f"{L}|{instr}"]["arms"][a]["R"]
                out[f"C {mk} {L} {instr} {a}"] = (round(float(R), 4), round(ref, 4)); bad += abs(R - ref) > 1e-9
y_all = {}
for mk, v in an["probe"].items():
    z = np.load(RES / "probe" / f"probe_{mk}_L8000.probs.npz")
    pr = z["real"].astype(np.float32); y = z["y"]
    acc = [(pr[l].argmax(-1) == y[:, None]).mean() for l in range(pr.shape[0])]
    out[f"probe {mk} max acc"] = (round(float(max(acc)), 4), round(v["signal"], 4)); bad += abs(max(acc) - v["signal"]) > 1e-3     # probs stored as float16: argmax ties can differ marginally
print(json.dumps(out, indent=1)); print("MISMATCHES", int(bad))
