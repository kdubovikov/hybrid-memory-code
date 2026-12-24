"""NLB-133 registered analysis.  Usage: python analyze_gate_spans.py <results_dir> <out_prefix> [--items-root ...]
Conventions (written to the registration record before the first scored job):
 follow  = recomputed from the stored reply text with the frozen labellers (LANG: D.lang_is; KEY / NIAH-in-document: exact match) or RULER's string_match_all for VT / NIAH-MK2 (independent
           re-implementation here: share of reference strings contained, case-insensitive); stored-vs-recomputed mismatches counted.
 R(arm)  = follow(arm) / follow(FULL), item-paired in a cell (model, layout, position, length).
 CI      = 90 % percentile interval (5th-95th) of 4,000 bootstrap resamples; LANG / KEY / NIAH cells resample the independent document sets (cluster j; the three languages of a document set stay
           together, pairing across arms preserved); RULER cells resample items.  Context-level bootstrap is stored as sensitivity (ci90_ctx).  Seed 20261225.
 testable = FULL follow >= 0.7 in the cell.
 H133a (3 testable 8K cells): d = follow(GATE9.1) - follow(SNAP9.1);  GATE_BEATS_SNAP: d >= +0.15 and CI lower > 0 (Holm over cells, one-sided p = share of resamples with d <= 0, alpha 0.10) in >= 2 of 3;
        SNAP_TIES: |d| <= 0.05 and CI inside [-0.10, +0.10] in >= 2; otherwise per cell.
 H133b: for each share in {5.5, 6.5, 9.1, 15}: meets if R(GATE_share) >= 0.9 and CI lower >= 0.8 in all 3 testable cells; smallest meeting share <= 6.5 = supported.  (Holm-adjusted p of R < 0.8 reported.)
 H133c: RULER VT 32K: UNTESTABLE unless R(TR5) <= 0.9;  GATE_REPAIRS_VT if R(GATE9.1) >= 0.97 and CI lower >= 0.93;  INSTRUCTION_ONLY if R(GATE9.1) <= R(TRM9.1) + 0.03;  else neither (reported)."""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import rebuild_prompts as D       # noqa: E402

SEED, NB = 20261225, 4000
SHARES = ["5.5", "6.5", "9.1", "15"]
PRIMARY = [("q4b", "L8", "Puser1"), ("q4b", "L8", "Pmid"), ("q9b", "L8", "Pmid")]


def load(d):
    rows = []
    for f in sorted(glob.glob(str(Path(d) / "*.jsonl"))):
        for line in open(f):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def score(r, arm):
    t = r["arms"][arm]["text"]
    if r["cell"] == "R":
        outs = r["outputs"]
        return sum(1.0 for o in outs if o.lower() in t.lower()) / len(outs)
    if r["instr"] == "LANG":
        return float(D.lang_is(t, r["lang"]))
    return float(D.key_ok(t, r["code"]))


def holm(ps):
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


class Cell:
    def __init__(self, rows, rng):
        self.rows = rows
        self.arms = [a for a in rows[0]["arms"] if all(a in r["arms"] for r in rows)]
        self.F = np.array([[score(r, a) for a in self.arms] for r in rows])
        self.ai = {a: i for i, a in enumerate(self.arms)}
        self.n = len(rows)
        cl = np.array([r["j"] for r in rows])
        self.cl = cl
        uc = sorted(set(cl.tolist()))
        self.S = np.array([self.F[cl == u].sum(0) for u in uc])             # [K, arms]
        self.N = np.array([(cl == u).sum() for u in uc], dtype=float)
        K = len(uc)
        self.idx = rng.integers(0, K, size=(NB, K))
        self.cidx = rng.integers(0, self.n, size=(NB, self.n))

    def fol(self, a):
        return float(self.F[:, self.ai[a]].mean())

    def _boot_sum(self, vec):
        return vec[self.idx].sum(1)

    def boot_follow(self, a):
        s = self._boot_sum(self.S[:, self.ai[a]])
        return s / self._boot_sum(self.N)

    def R(self, a):
        full = self.F[:, self.ai["FULL"]].sum()
        return float(self.F[:, self.ai[a]].sum() / max(full, 1e-9))

    def boot_R(self, a):
        return self._boot_sum(self.S[:, self.ai[a]]) / np.maximum(self._boot_sum(self.S[:, self.ai["FULL"]]), 1e-9)

    def diff(self, a, b):
        d = float(self.F[:, self.ai[a]].mean() - self.F[:, self.ai[b]].mean())
        bs = self._boot_sum(self.S[:, self.ai[a]] - self.S[:, self.ai[b]]) / self._boot_sum(self.N)
        ctx = (self.F[:, self.ai[a]] - self.F[:, self.ai[b]])[self.cidx].mean(1)
        return dict(diff=d, ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], p_le0=float((bs <= 0).mean()), ci90_ctx=[float(np.percentile(ctx, 5)), float(np.percentile(ctx, 95))])

    def Rdiff(self, a, b):
        d = self.R(a) - self.R(b)
        bs = self.boot_R(a) - self.boot_R(b)
        return dict(diff=float(d), ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], p_le0=float((bs <= 0).mean()))

    def Rci(self, a):
        bs = self.boot_R(a)
        return [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]


def cover_stats(rows, arm):
    vals, mx = [], []
    for r in rows:
        c = r["info"]["cover"].get(arm)
        if isinstance(c, dict):
            v = [x for x in c.values() if x is not None]
            if v:
                vals.append(np.mean(v)); mx.append(max(v))
        elif c is not None:
            vals.append(c); mx.append(c)
    return dict(mean=float(np.mean(vals)) if vals else None, max_group_mean=float(np.mean(mx)) if mx else None)


def main(rdir, outp):
    rows = load(rdir)
    rng = np.random.default_rng(SEED)
    mism = 0
    for r in rows:
        for a, v in r["arms"].items():
            if abs(float(v["follow"]) - score(r, a)) > 1e-9:
                mism += 1
    cells = {}
    for r in rows:
        key = (r["model"], r["cell"], r["pos"] if r["cell"] != "R" and r["instr"] == "LANG" else r["instr"], r["L"])
        cells.setdefault(key, []).append(r)
    res = dict(n_rows=len(rows), recompute_mismatches=mism, cells={}, verdicts={})
    C = {}
    for key, rs in sorted(cells.items(), key=lambda kv: str(kv[0])):
        c = Cell(rs, rng)
        C[key] = c
        name = "|".join(str(x) for x in key)
        o = dict(n=c.n, n_clusters=len(c.N), follow={a: c.fol(a) for a in c.arms}, R={}, R_ci90={})
        for a in c.arms:
            if a != "FULL" and c.fol("FULL") > 0:
                o["R"][a] = c.R(a)
                o["R_ci90"][a] = c.Rci(a)
        o["testable"] = bool(c.fol("FULL") >= 0.7)
        pairs = [(f"GATE{s}", f"SNAP{s}") for s in SHARES] + [(f"GATE{s}", f"TRM{s}") for s in SHARES] + [(f"SNAP{s}", f"TRM{s}") for s in SHARES] + \
                [("GATE9.1", "RAND9.1"), ("GATE9.1", "DECAY9.1"), ("GATE9.1", "BETA9.1"), ("SNAP9.1", "DECAY9.1"), ("GATE9.1", "TR5"), ("SNAP9.1", "TR5"), ("GATE9.1", "HT5"), ("SNAP9.1", "HT5"),
                 ("GATE9.1", "ROLE5"), ("SNAP9.1", "ROLE5")]
        o["diffs"] = {f"{a}-{b}": c.diff(a, b) for a, b in pairs if a in c.arms and b in c.arms}
        o["info"] = dict(b_mean=float(np.mean([r["b"] for r in rs])),
                         share={a: float(np.mean([(np.mean(list(r["info"]["tokens"][a].values())) if isinstance(r["info"]["tokens"].get(a), dict) else r["info"]["tokens"].get(a, np.nan)) / r["b"] for r in rs]))
                                for a in c.arms if a not in ("FULL",) and a in rs[0]["info"]["tokens"]},
                         cover={a: cover_stats(rs, a) for a in c.arms if a != "FULL" and a in rs[0]["info"]["cover"] and rs[0]["info"]["cover"][a] is not None},
                         overlap_gate_snap91=float(np.mean([np.mean(list(r["info"].get("overlap_gate_snap91", {"x": np.nan}).values())) for r in rs])),
                         time_prefill=float(np.mean([r["tm"]["prefill"] for r in rs])), time_gen=float(np.mean([r["tm"]["gen"] for r in rs])))
        res["cells"][name] = o
    V = res["verdicts"]
    # ------------------------------------------------------------------ H133a
    prim = [(k, C[k]) for k in C if (k[0], k[1], k[2]) in PRIMARY and k[3] == 8000]
    ha = dict(cells={})
    ps = {}
    for k, c in prim:
        if c.fol("FULL") >= 0.7:
            ps["|".join(map(str, k))] = c.diff("GATE9.1", "SNAP9.1")["p_le0"]
    hp = holm(ps) if ps else {}
    beats = ties = 0
    for k, c in prim:
        nm = "|".join(map(str, k))
        d = c.diff("GATE9.1", "SNAP9.1")
        testable = c.fol("FULL") >= 0.7
        b_ok = testable and d["diff"] >= 0.15 and d["ci90"][0] > 0 and hp.get(nm, 1) <= 0.10
        t_ok = testable and abs(d["diff"]) <= 0.05 and d["ci90"][0] >= -0.10 and d["ci90"][1] <= 0.10
        beats += b_ok; ties += t_ok
        ha["cells"][nm] = dict(testable=testable, FULL=c.fol("FULL"), GATE=c.fol("GATE9.1"), SNAP=c.fol("SNAP9.1"), TRM=c.fol("TRM9.1"), diff=d, holm_p=hp.get(nm), beats=bool(b_ok), ties=bool(t_ok))
    ha["n_testable"] = len(ps)
    ha["verdict"] = "GATE_BEATS_SNAP" if beats >= 2 else ("SNAP_TIES" if ties >= 2 else "PER_CELL")
    ha["beats_cells"], ha["ties_cells"] = int(beats), int(ties)
    V["H133a"] = ha
    # ------------------------------------------------------------------ H133b
    hb = dict(shares={})
    for s in SHARES:
        rec, allmeet, hpv = {}, True, {}
        for k, c in prim:
            nm = "|".join(map(str, k))
            if c.fol("FULL") < 0.7:
                continue
            bs = c.boot_R(f"GATE{s}")
            r_, lo = c.R(f"GATE{s}"), float(np.percentile(bs, 5))
            rec[nm] = dict(R=r_, ci90=[lo, float(np.percentile(bs, 95))], p_R_lt_08=float((bs < 0.8).mean()))
            hpv[nm] = rec[nm]["p_R_lt_08"]
            allmeet = allmeet and (r_ >= 0.9 and lo >= 0.8)
        hh = holm(hpv) if hpv else {}
        for nm in rec:
            rec[nm]["holm_p"] = hh[nm]
        hb["shares"][s] = dict(cells=rec, meets=bool(allmeet and len(rec) >= 1), holm_ok=bool(all(v <= 0.10 for v in hh.values())) if hh else None)
        # same for SNAP and TRM (comparison curves)
        for fam in ("SNAP", "TRM"):
            hb["shares"][s][f"{fam}_R"] = {nm: C[k].R(f"{fam}{s}") for k, _ in prim for nm in ["|".join(map(str, k))] if C[k].fol("FULL") >= 0.7}
    meeting = [s for s in SHARES if hb["shares"][s]["meets"]]
    hb["smallest_meeting_share"] = meeting[0] if meeting else None
    hb["verdict"] = "SUPPORTED" if meeting and float(meeting[0]) <= 6.5 else "NOT_SUPPORTED"
    V["H133b"] = hb
    # ------------------------------------------------------------------ H133c
    hc = {}
    for k in C:
        if k[1] == "R" and k[2] == "VT":
            c = C[k]
            r_tr5 = c.R("TR5") if c.fol("FULL") > 0 else None
            e = dict(L=k[3], FULL=c.fol("FULL"), R_TR5=r_tr5, R_TR5_ci90=c.Rci("TR5"), R_GATE=c.R("GATE9.1"), R_GATE_ci90=c.Rci("GATE9.1"), R_SNAP=c.R("SNAP9.1"), R_SNAP_ci90=c.Rci("SNAP9.1"),
                     R_TRM=c.R("TRM9.1"), R_RAND=c.R("RAND9.1"), R_DECAY=c.R("DECAY9.1"), R_BETA=c.R("BETA9.1"), GATE_minus_TRM=c.Rdiff("GATE9.1", "TRM9.1"), GATE_minus_TR5=c.Rdiff("GATE9.1", "TR5"))
            if r_tr5 is None or r_tr5 > 0.9:
                e["verdict"] = "UNTESTABLE (R(TR5) > 0.9)"
            elif e["R_GATE"] >= 0.97 and e["R_GATE_ci90"][0] >= 0.93:
                e["verdict"] = "GATE_REPAIRS_VT"
            elif e["R_GATE"] <= e["R_TRM"] + 0.03:
                e["verdict"] = "INSTRUCTION_ONLY"
            else:
                e["verdict"] = "PARTIAL (neither rule)"
            hc[str(k[3])] = e
    V["H133c"] = hc
    Path(outp + "_results.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps({k: (v if k != "H133b" else {kk: vv for kk, vv in v.items() if kk != "shares"}) for k, v in V.items()}, indent=1, default=float)[:6000])
    print("mismatches", mism, "rows", len(rows))
    return res, C


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
