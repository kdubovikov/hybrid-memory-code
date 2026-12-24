"""NLB-80R independent recomputation of the decision numbers (A8).  Does not import analyze_tail_replay_draw4: reads the raw reply jsonl, takes follow flags from the stored per-reply `follow` field (the frozen labeller's output at generation time),
counts the paired FULL / TR5 contingency by hand, and bootstraps R(TR5) with a different seed, 10,000 resamples, plain-python percentile (not the registered 2,000 / seed 20261217), over contexts and over document sets j.
Usage: python recompute_tail_replay_draw4.py <results_dir> <out_json>"""
import sys, json, glob, random
from pathlib import Path
res, outp = sys.argv[1:3]
rows = []
for f in glob.glob(res + "/*_d4_L30000_*.jsonl"):
    rows += [json.loads(l) for l in open(f)]
out = {}
def pct(v, q):
    v = sorted(x for x in v if x == x); k = (len(v) - 1) * q; lo = int(k); hi = min(lo + 1, len(v) - 1)
    return v[lo] + (v[hi] - v[lo]) * (k - lo)
for mk in ("q27b", "q35m", "q36d"):
    for ins in ("LANG", "KEY"):
        rs = [r for r in rows if r["model"] == mk and r["instr"] == ins]
        if not rs: continue
        F = [int(bool(r["arms"]["FULL"]["follow"])) for r in rs]; T = [int(bool(r["arms"]["TR5"]["follow"])) for r in rs]; H = [int(bool(r["arms"]["HT5"]["follow"])) for r in rs]
        n = len(rs)
        cont = dict(n11=sum(a and b for a, b in zip(F, T)), n10=sum(a and not b for a, b in zip(F, T)), n01=sum((not a) and b for a, b in zip(F, T)), n00=sum((not a) and (not b) for a, b in zip(F, T)))
        R = sum(T) / sum(F) if sum(F) else None
        random.seed(777)
        bs = []; bc = []
        js = sorted({r["j"] for r in rs}); byj = {j: [i for i, r in enumerate(rs) if r["j"] == j] for j in js}
        for _ in range(10000):
            idx = [random.randrange(n) for _ in range(n)]
            fs = sum(F[i] for i in idx); bs.append(sum(T[i] for i in idx) / fs if fs else float("nan"))
            jj = [random.choice(js) for _ in js]; idc = [i for j in jj for i in byj[j]]
            fs = sum(F[i] for i in idc); bc.append(sum(T[i] for i in idc) / fs if fs else float("nan"))
        out[f"{mk}|{ins}"] = dict(n=n, FULL=sum(F) / n, TR5=sum(T) / n, HT5=sum(H) / n, contingency_FULL_x_TR5=cont, R_TR5=R, R_HT5=(sum(H) / sum(F) if sum(F) else None),
                                  ci90_context_10000=[pct(bs, .05), pct(bs, .95)], ci90_docset_10000=[pct(bc, .05), pct(bc, .95)],
                                  p_R_ge_0p6=sum(x >= 0.6 for x in bs if x == x) / len(bs), p_R_le_0p75=sum(x <= 0.75 for x in bs if x == x) / len(bs))
Path(outp).write_text(json.dumps(out, indent=1)); print(json.dumps(out, indent=1))
