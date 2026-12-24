"""NLB-133R registered analysis (written and frozen before any job; conventions logged in the registration record 'NLB-133R EXECUTION DETAILS').
Usage: python analyze_gate_spans_draw2.py <results_dir> <out_prefix> [--old <NLB-133 results dir>]
Reuses NLB-133's frozen analysis code by import (analyze_gate_spans: load, score, holm, Cell = paired bootstrap resampling document sets).
Primary (4 registered cells): d = follow(GATE9.1) - follow(SNAP9.1), paired by context, one-sided percentile bootstrap over document sets (4,000 resamples, seed 20261215),
  p = (1 + #{d* <= 0}) / (B + 1); testable = FULL follow >= 0.7 (else excluded, Holm family shrinks); Holm over the testable cells, one-sided alpha 0.05; a cell holds if Holm p < 0.05 and d > 0.
  REPLICATES: every testable cell holds; PARTIAL: at least half of the testable cells hold (not all); FAILS: otherwise (also if no cell is testable: UNTESTABLE).
Secondary (descriptive, no gating): GATE-SNAP at 6.5 % (8K cells), GATE/SNAP vs TRM and TR5, instruction-token coverage, pooled with NLB-133's rows (cluster ids offset)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import analyze_gate_spans as AG   # noqa: E402  (frozen NLB-133 code)

SEED, NB = 20261215, AG.NB
CELLS = [("q4b", "L8", "Pmid", 8000), ("q9b", "L8", "Pmid", 8000), ("q9b", "S30", "Psys", 30000), ("q35m", "S30", "Psys", 30000)]


def cell_rows(rows, model, cell, pos, L):
    return [r for r in rows if r["model"] == model and r["cell"] == cell and r["instr"] == "LANG" and r["pos"] == pos and r["L"] == L]


def p_one_sided(c, a, b):
    d = c.diff(a, b)
    k = int(round(d["p_le0"] * NB))
    d["p"] = (1 + k) / (NB + 1)
    return d


def py_recompute(rows, a, b, seed=1):
    """independent pure-python recompute of one paired difference with its own bootstrap (no numpy Cell class)."""
    import random, collections
    by = collections.defaultdict(list)
    for r in rows:
        by[r["j"]].append((AG.score(r, a), AG.score(r, b)))
    ks = sorted(by)
    n = sum(len(v) for v in by.values())
    d = sum(x - y for v in by.values() for x, y in v) / n
    rnd = random.Random(seed)
    le = 0
    for _ in range(NB):
        tot = cnt = 0
        for _ in ks:
            v = by[ks[rnd.randrange(len(ks))]]
            tot += sum(x - y for x, y in v); cnt += len(v)
        le += (tot / cnt) <= 0
    return d, (1 + le) / (NB + 1)


def main(rdir, outp, old=None):
    rows = AG.load(rdir)
    rng = np.random.default_rng(SEED)
    mism = sum(1 for r in rows for a, v in r["arms"].items() if abs(float(v["follow"]) - AG.score(r, a)) > 1e-9)
    res = dict(n_rows=len(rows), recompute_mismatches=mism, cells={}, primary={}, secondary={})
    C, testable, ps = {}, {}, {}
    for (mk, cell, pos, L) in CELLS:
        nm = f"{mk}|{cell}|{pos}|{L}"
        rs = cell_rows(rows, mk, cell, pos, L)
        if not rs:
            res["cells"][nm] = dict(n=0, note="no rows")
            continue
        c = AG.Cell(rs, rng)
        C[nm] = c
        full = c.fol("FULL")
        o = dict(n=c.n, n_clusters=len(c.N), follow={a: c.fol(a) for a in c.arms}, testable=bool(full >= 0.7))
        o["diffs"] = {}
        for a, b in [("GATE9.1", "SNAP9.1"), ("GATE9.1", "TRM9.1"), ("SNAP9.1", "TRM9.1"), ("GATE9.1", "TR5"), ("SNAP9.1", "TR5"), ("GATE6.5", "SNAP6.5"), ("GATE6.5", "TRM6.5"), ("SNAP6.5", "TRM6.5"), ("GATE9.1", "FULL"), ("SNAP9.1", "FULL")]:
            if a in c.arms and b in c.arms:
                o["diffs"][f"{a}-{b}"] = p_one_sided(c, a, b)
        o["R"] = {a: c.R(a) for a in c.arms if a != "FULL" and full > 0}
        o["cover"] = {a: AG.cover_stats(rs, a) for a in c.arms if a != "FULL" and a in rs[0]["info"]["cover"] and rs[0]["info"]["cover"][a] is not None}
        o["overlap_gate_snap91"] = float(np.mean([np.mean(list(r["info"].get("overlap_gate_snap91", {"x": np.nan}).values())) for r in rs]))
        res["cells"][nm] = o
        if full >= 0.7:
            ps[nm] = o["diffs"]["GATE9.1-SNAP9.1"]["p"]
    hp = AG.holm(ps) if ps else {}
    holds = 0
    for nm, o in res["cells"].items():
        if not o.get("n"):
            continue
        d = o["diffs"]["GATE9.1-SNAP9.1"]
        h = bool(o["testable"] and hp[nm] < 0.05 and d["diff"] > 0)
        holds += h
        res["primary"][nm] = dict(testable=o["testable"], FULL=o["follow"]["FULL"], GATE=o["follow"]["GATE9.1"], SNAP=o["follow"]["SNAP9.1"], TRM=o["follow"]["TRM9.1"], diff=d["diff"], ci90=d["ci90"], ci90_ctx=d["ci90_ctx"], p=d["p"], holm_p=hp.get(nm), holds=h)
    nt = len(ps)
    res["n_testable"], res["n_holds"] = nt, int(holds)
    res["class"] = "UNTESTABLE" if nt == 0 else "REPLICATES" if holds == nt else "PARTIAL" if holds * 2 >= nt else "FAILS"
    # independent pure-python recompute of the four primary differences
    ind = {}
    for (mk, cell, pos, L) in CELLS:
        nm = f"{mk}|{cell}|{pos}|{L}"
        rs = cell_rows(rows, mk, cell, pos, L)
        if rs and all("GATE9.1" in r["arms"] and "SNAP9.1" in r["arms"] for r in rs):
            d, p = py_recompute(rs, "GATE9.1", "SNAP9.1")
            ind[nm] = dict(diff=d, p=p, diff_match=abs(d - res["cells"][nm]["diffs"]["GATE9.1-SNAP9.1"]["diff"]) < 1e-12, p_abs_diff=abs(p - res["cells"][nm]["diffs"]["GATE9.1-SNAP9.1"]["p"]))
    res["independent_recompute"] = ind
    # pooled with NLB-133 (descriptive)
    if old:
        orows = AG.load(old)
        pooled = {}
        for (mk, cell, pos, L) in CELLS:
            nm = f"{mk}|{cell}|{pos}|{L}"
            a_ = cell_rows(rows, mk, cell, pos, L)
            b_ = [dict(r, j=r["j"] + 1000) for r in cell_rows(orows, mk, cell, pos, L)]
            if a_ and b_:
                rs = a_ + b_
                c = AG.Cell(rs, np.random.default_rng(SEED))
                if all(k in c.arms for k in ("GATE9.1", "SNAP9.1")):
                    pooled[nm] = dict(n_new=len(a_), n_old=len(b_), FULL=c.fol("FULL"), GATE=c.fol("GATE9.1"), SNAP=c.fol("SNAP9.1"), diff=c.diff("GATE9.1", "SNAP9.1"))
        res["secondary"]["pooled_with_NLB133"] = pooled
    Path(outp + "_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(dict(n_rows=len(rows), mismatches=mism, **{k: res[k] for k in ("n_testable", "n_holds", "class", "primary", "independent_recompute")}), indent=1, default=float))
    return res


if __name__ == "__main__":
    old = sys.argv[sys.argv.index("--old") + 1] if "--old" in sys.argv else None
    main(sys.argv[1], sys.argv[2], old)
