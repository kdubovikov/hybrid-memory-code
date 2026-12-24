"""NLB-81 POST-HOC descriptive analysis (not part of the registered, frozen analysis; written after the first interim reading showed that the 9B 30K cells are untestable).
Absolute follow rates per arm (with 90 % bootstrap CIs over contexts and over (draw, doc set) clusters) and paired differences of follow rates between policies, for EVERY (model, L, position) cell,
testable or not.  Differences are of rates (percentage points), so they stay interpretable where FULL follow is near 0.  Usage: python analyze_conversation_settings_extra.py <results_dir> <out_prefix>"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import analyze_conversation_settings as A

NB, SEED = 2000, 20261218
PAIRS = [("ROLE5", "FULL"), ("ROLE5", "TR5"), ("ROLE5", "TRM"), ("GATE5", "TR5"), ("GATE5", "TRM"), ("GATE5", "RAND"), ("GATE5", "ROLE5"), ("GATE5", "PAGEM"), ("ORACLE", "ROLE5"), ("ROLE5", "PAGEM"), ("PAGEM", "RAND"), ("TRM", "TR5")]


def main(rdir, outp):
    rows = A.load(rdir)
    rng = np.random.default_rng(SEED)
    cells = {}
    for r in rows:
        cells.setdefault((r["model"], r["L"], r["pos"] if r["instr"] == "LANG" else r["instr"]), []).append(r)
    res = {}
    for key, rs in sorted(cells.items()):
        arms = [a for a in A.ARMS if all(a in r["arms"] for r in rs)]
        pergroup = [a for a in rs[0]["arms"] if a.startswith("G") and a[1:].isdigit() and a != "GATE5"]
        arms += pergroup
        F = np.array([[A.follow(r, a) for a in arms] for r in rs], dtype=float)
        ai = {a: i for i, a in enumerate(arms)}
        n = len(rs)
        idx = rng.integers(0, n, size=(NB, n))
        cl = {}
        for i, r in enumerate(rs):
            cl.setdefault((r["draw"], r["j"]), []).append(i)
        keys = list(cl)
        cidx = rng.integers(0, len(keys), size=(NB, len(keys)))
        csel = [np.concatenate([cl[keys[k]] for k in row]) for row in cidx]
        ci = lambda v: [float(np.percentile(v, 5)), float(np.percentile(v, 95))]
        out = dict(n=n, full_follow=float(F[:, ai["FULL"]].mean()), rate={}, rate_ci90={}, rate_ci90_cluster={}, diff={})
        for a in arms:
            f = F[:, ai[a]]
            out["rate"][a] = float(f.mean())
            out["rate_ci90"][a] = ci(f[idx].mean(1))
            out["rate_ci90_cluster"][a] = ci(np.array([f[s].mean() for s in csel]))
        for a, b in PAIRS:
            if a in ai and b in ai:
                d = F[:, ai[a]] - F[:, ai[b]]
                out["diff"][f"{a}-{b}"] = dict(diff=float(d.mean()), ci90=ci(d[idx].mean(1)), ci90_cluster=ci(np.array([d[s].mean() for s in csel])))
        res["|".join(map(str, key))] = out
    Path(outp + ".json").write_text(json.dumps(res, indent=1))
    lines = ["cell | n | follow rate per arm (FULL, TR5, TRM, PAGE128, PAGEM, ROLE5, GATE5, RAND, ORACLE)"]
    for k, c in res.items():
        lines.append(f"{k} | {c['n']} | " + " ".join(f"{a}={c['rate'][a]:.2f}" for a in ("FULL", "TR5", "TRM", "PAGE128", "PAGEM", "ROLE5", "GATE5", "RAND", "ORACLE") if a in c["rate"]))
        lines.append("    diffs (pp, 90% CI): " + "; ".join(f"{p} {100 * v['diff']:+.0f} [{100 * v['ci90'][0]:+.0f},{100 * v['ci90'][1]:+.0f}]" for p, v in c["diff"].items() if p in ("ROLE5-FULL", "ROLE5-TRM", "GATE5-TRM", "GATE5-RAND", "GATE5-ROLE5")))
    Path(outp + ".txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
