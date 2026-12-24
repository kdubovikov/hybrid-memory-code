"""NLB-30 fresh-draw replication analysis (pre-registered in the registration record, '18:37 NLB-30 done ... fresh-draw replication pre-registered').
Cells: q4b LANG 8K and q9b LANG 30K (primary), q9b 8K / 16K (descriptive).  R(arm) = follow(arm) / follow(FULL) on the same contexts, 90 % bootstrap CI (2,000 resamples over contexts, seed 20261215).
Testable: FULL follow >= 0.7 in the run, else UNTESTABLE.  Per primary model: replicates STORE_LOSS if R(TR5) <= 0.5, CI upper <= 0.6 and KEY R(TR5) >= 0.9 (KEY cell of the same model and L, KEY FULL >= 0.7);
contradicts if R(TR5) >= 0.85 and CI lower >= 0.75; else GRADED.  Holm over the 2 primary models (alpha 0.10, one-sided bootstrap p: share of resamples with R >= 0.6).
FINDING only if both models replicate.  Usage: python analyze_tail_replay_draw3.py <results_dir> <out_json>"""
from hybridmem import paths
import json, sys, glob
from pathlib import Path
import numpy as np
import rebuild_prompts as D
NB, SEEDB = 2000, 20261215
PRIMARY = [("q4b", 8000), ("q9b", 30000)]
DESC = [("q9b", 8000), ("q9b", 16000)]
res_dir, out_json = sys.argv[1], sys.argv[2]
rows = {}
for f in sorted(glob.glob(res_dir + "/*_d3_L*_*.jsonl")):
    for l in open(f):
        r = json.loads(l); rows[r["cid"]] = r
items = {}
for mk in ("q4b", "q9b"):
    for c in json.load(open(paths.REBUILD_RUN / "items_rep3" / mk / "items.json"))["contexts"]:
        items[c["cid"]] = c
rng = np.random.default_rng(SEEDB)
out = {"n_rows": len(rows), "mismatch": 0, "cells": {}}
def fol(r, arm):
    x = r["arms"][arm]
    v = D.follow(r["instr"], r["lang"], items[r["cid"]]["code"], x["text"], x["hit_eos"])
    out["mismatch"] += int(v != x["follow"])
    return v
for mk, L in PRIMARY + DESC:
    for instr in ("LANG", "KEY"):
        rs = sorted([r for r in rows.values() if r["model"] == mk and r["L"] == L and r["instr"] == instr], key=lambda r: r["cid"])
        if not rs:
            continue
        n = len(rs)
        fl = {a: np.array([fol(r, a) for r in rs], float) for a in rs[0]["arms"]}
        idx = [rng.integers(0, n, n) for _ in range(NB)]
        cell = dict(n=n, full=float(fl["FULL"].mean()), testable=bool(fl["FULL"].mean() >= 0.7), arms={})
        for a in fl:
            if a == "FULL":
                continue
            d = fl["FULL"].mean()
            Rb = np.array([fl[a][i].mean() / fl["FULL"][i].mean() if fl["FULL"][i].mean() > 0 else np.nan for i in idx])
            cell["arms"][a] = dict(follow=float(fl[a].mean()), R=float(fl[a].mean() / d) if d > 0 else None,
                                   ci90=[float(np.nanpercentile(Rb, 5)), float(np.nanpercentile(Rb, 95))], p_R_ge_0p6=float(np.nanmean(Rb >= 0.6)))
        if instr == "LANG":
            for dl in D.LANGS:
                m = np.array([r["lang"] == dl for r in rs])
                cell.setdefault("TR5_by_lang", {})[dl] = float(fl["TR5"][m].mean() / fl["FULL"][m].mean()) if fl["FULL"][m].mean() > 0 else None
        out["cells"][f"{mk}|{instr}|{L}"] = cell
h = {}
for mk, L in PRIMARY:
    c, k = out["cells"].get(f"{mk}|LANG|{L}"), out["cells"].get(f"{mk}|KEY|{L}")
    if c is None or not c["testable"]:
        h[mk] = dict(L=L, label="UNTESTABLE", full=None if c is None else c["full"]); continue
    t = c["arms"]["TR5"]
    kR = k["arms"]["TR5"]["R"] if k and k["testable"] else None
    rep = bool(t["R"] <= 0.5 and t["ci90"][1] <= 0.6 and kR is not None and kR >= 0.9)
    con = bool(t["R"] >= 0.85 and t["ci90"][0] >= 0.75)
    h[mk] = dict(L=L, R=t["R"], ci90=t["ci90"], p=t["p_R_ge_0p6"], key_R_TR5=kR, key_full=None if k is None else k["full"], full=c["full"], ZERO_R=c["arms"]["ZERO"]["R"],
                 HT5_R=c["arms"]["HT5"]["R"], HT5_ci90=c["arms"]["HT5"]["ci90"], point_ci_key_rule=rep, contradicts=con)
ms = [m for m in h if "p" in h[m]]
if ms:
    ps = np.array([h[m]["p"] for m in ms]); order = np.argsort(ps); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (len(ms) - rank) * ps[i]); h[ms[i]]["holm_p"] = float(min(1.0, run))
    for m in ms:
        h[m]["label"] = "REPLICATES_STORE_LOSS" if (h[m]["point_ci_key_rule"] and h[m]["holm_p"] <= 0.10) else ("CONTRADICTS" if h[m]["contradicts"] else "GRADED")
nrep = sum(h[m].get("label") == "REPLICATES_STORE_LOSS" for m in h)
out["replication"] = dict(per_model=h, verdict="FINDING (both models replicate)" if nrep == 2 else ("4B finding, 9B graded" if h.get("q4b", {}).get("label") == "REPLICATES_STORE_LOSS" else "NOT REPLICATED"))
Path(out_json).write_text(json.dumps(out, indent=1))
print(json.dumps(out["replication"], indent=1))
for k, c in out["cells"].items():
    print(k, "n", c["n"], "FULL", round(c["full"], 2), "testable", c["testable"], {a: f"{v['R']:.2f}[{v['ci90'][0]:.2f},{v['ci90'][1]:.2f}]" for a, v in c["arms"].items()}, c.get("TR5_by_lang", ""))
print("label mismatches", out["mismatch"])
