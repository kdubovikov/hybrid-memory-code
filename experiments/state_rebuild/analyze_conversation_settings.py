"""NLB-81 registered analysis.  Usage: python analyze_conversation_settings.py <results_dir> <out_prefix>
Definitions (as registered + conventions logged before any scored job):
 follow  = recomputed from the stored reply text with the frozen labellers (LANG: D.lang_is; KEY / NIAH: exact match); stored-vs-recomputed mismatches counted.
 R(arm)  = follow(arm) / follow(FULL), item-paired on the same contexts of a (model, L, position) cell; draws and languages pooled.
 CI      = 5th-95th percentile of 2,000 bootstrap resamples over contexts (seed 20261217); cluster bootstrap over (draw, doc set) stored as sensitivity (ci90_cluster), not used for decisions.
 testable = FULL follow >= 0.7 over the run (cell = model, L, position).
 H81a   : testable cells with position in {Psys, Puser1, Pmid}: pass if R(ROLE5) >= 0.9 and CI lower >= 0.8 and Holm-adjusted one-sided p (share of resamples with R < 0.8) <= 0.10;
          controls KEY (Psys) and NIAH (Pdoc50) of the same (model, L): R(ROLE5) >= 0.95 (point).  Verdict FIX_HOLDS if all testable cells and their controls pass, else PARTIAL / NOT_HOLDING.
 H81b   : same cells: pass if R(GATE5) >= 0.8, CI lower >= 0.7, GATE5 - TR5 >= +0.3 with paired CI lower > 0, Holm over cells on p = max(p[R(GATE5) < 0.7], p[GATE5 - TR5 <= 0]) <= 0.10,
          and GATE5 - RAND >= +0.2 (point; deflating baseline).  Verdict GATE_WORKS if all testable cells pass, else PARTIAL / NOT_WORKING.
"""
from __future__ import annotations
import glob, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
import rebuild_prompts as D       # noqa: E402

SEED = 20261217
NB = 2000
ARMS = ["FULL", "ZERO", "TR5", "TRM", "PAGE128", "PAGEM", "ROLE5", "GATE5", "RAND", "ORACLE"]
LANGPOS = ["Psys", "Puser1", "Pmid", "Ptool"]
PRIMARY = ["Psys", "Puser1", "Pmid"]


def load(d):
    rows = []
    for f in sorted(glob.glob(str(Path(d) / "*.jsonl"))):
        for line in open(f):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def follow(r, arm):
    t = r["arms"][arm]["text"]
    if r["instr"] == "LANG":
        return bool(D.lang_is(t, r["lang"]))
    return bool(D.key_ok(t, r["code"]))


def holm(ps):
    """ps: dict name -> p; returns dict name -> adjusted p"""
    items = sorted(ps.items(), key=lambda kv: kv[1])
    m = len(items)
    out, run = {}, 0.0
    for i, (k, p) in enumerate(items):
        run = max(run, min(1.0, (m - i) * p))
        out[k] = run
    return out


def ratio(f_arm, f_full):
    return f_arm.sum(-1) / np.maximum(f_full.sum(-1), 1e-9)


def cell_stats(rows, arms, rng):
    """rows of one cell -> follow matrix [n, arms], bootstrap R and differences"""
    n = len(rows)
    F = np.array([[follow(r, a) for a in arms] for r in rows], dtype=float)
    ai = {a: i for i, a in enumerate(arms)}
    idx = rng.integers(0, n, size=(NB, n))
    # cluster ids (draw, j)
    cl = np.array([hash((r["draw"], r["j"])) for r in rows])
    ucl = {c: np.where(cl == c)[0] for c in np.unique(cl)}
    keys = list(ucl)
    cidx = rng.integers(0, len(keys), size=(NB, len(keys)))
    out = dict(n=n, follow={a: float(F[:, ai[a]].mean()) for a in arms}, R={}, ci90={}, ci90_cluster={}, boots={})
    full = F[:, ai["FULL"]]
    for a in arms:
        if a == "FULL":
            continue
        fa = F[:, ai[a]]
        out["R"][a] = float(fa.sum() / max(full.sum(), 1e-9))
        bs = fa[idx].sum(1) / np.maximum(full[idx].sum(1), 1e-9)
        out["boots"][a] = bs
        out["ci90"][a] = [float(np.percentile(bs, 5)), float(np.percentile(bs, 95))]
        cb = []
        for row in cidx:
            sel = np.concatenate([ucl[keys[k]] for k in row])
            cb.append(fa[sel].sum() / max(full[sel].sum(), 1e-9))
        out["ci90_cluster"][a] = [float(np.percentile(cb, 5)), float(np.percentile(cb, 95))]
    out["_F"], out["_idx"], out["_ai"] = F, idx, ai
    return out


def diff_ci(st, a, b):
    bs = st["boots"][a] - st["boots"][b]
    d = st["R"][a] - st["R"][b]
    return dict(diff=float(d), ci90=[float(np.percentile(bs, 5)), float(np.percentile(bs, 95))], p_le0=float((bs <= 0).mean()))


def main(rdir, outp):
    rows = load(rdir)
    rng = np.random.default_rng(SEED)
    mism = 0
    for r in rows:
        for a, v in r["arms"].items():
            if bool(v["follow"]) != follow(r, a):
                mism += 1
    cells = {}
    for r in rows:
        key = (r["model"], r["L"], r["pos"] if r["instr"] == "LANG" else r["instr"])
        cells.setdefault(key, []).append(r)
    res = dict(n_rows=len(rows), recompute_mismatches=mism, cells={}, notes=[])
    stats = {}
    for key, rs in sorted(cells.items()):
        arms = [a for a in ARMS if all(a in r["arms"] for r in rs)]
        st = cell_stats(rs, arms, rng)
        mk, L, pos = key
        full = st["follow"]["FULL"]
        info = [r["info"] for r in rs]
        b = np.array([r["b"] for r in rs], dtype=float)
        share = {}
        for a in arms:
            if a in ("FULL", "ZERO"):
                continue
            vals = []
            for r in rs:
                t = r["info"]["tokens"][a]
                vals.append((np.mean(list(t.values())) if isinstance(t, dict) else t) / r["b"])
            share[a] = float(np.mean(vals))
        cover = {}
        for a in ("ROLE5", "GATE5", "RAND", "ORACLE", "PAGEM", "TRM"):
            if a in arms:
                v = []
                for r in rs:
                    cv = r["info"]["cover"][a]
                    v.append(np.mean(list(cv.values())) if isinstance(cv, dict) else cv)
                cover[a] = float(np.mean(v))
        by_draw = {}
        for dr in (1, 2):
            sub = [i for i, r in enumerate(rs) if r["draw"] == dr]
            if sub and st["_F"][sub, st["_ai"]["FULL"]].sum() > 0:
                by_draw[dr] = {a: float(st["_F"][sub, st["_ai"][a]].sum() / st["_F"][sub, st["_ai"]["FULL"]].sum()) for a in arms if a != "FULL"}
        tmean = {k: float(np.mean([r["tm"][k] for r in rs])) for k in ("prefill", "select", "gen")}
        rtm = {a: float(np.mean([r["rt"][a] for r in rs])) for a in rs[0]["rt"]}
        res["cells"]["|".join(map(str, key))] = dict(model=mk, L=L, pos=pos, n=st["n"], full_follow=full, testable=bool(full >= 0.7), follow=st["follow"], R=st["R"], ci90=st["ci90"],
                                                     ci90_cluster=st["ci90_cluster"], replay_share=share, instr_cover=cover, R_by_draw=by_draw, mean_b=float(b.mean()),
                                                     time_s=tmean, replay_time_s=rtm)
        stats[key] = st
    # ------------------------------------------------------------------ H81a / H81b
    ha, hb = {}, {}
    for key, st in stats.items():
        mk, L, pos = key
        if pos not in PRIMARY or st["follow"]["FULL"] < 0.7:
            continue
        ctl = {}
        for cp in ("KEY", "NIAH"):
            ck = (mk, L, cp)
            if ck in stats and stats[ck]["follow"]["FULL"] >= 0.7:
                ctl[cp] = stats[ck]["R"]["ROLE5"]
            else:
                ctl[cp] = None       # not evaluable (control FULL < 0.7 or missing)
        bs = st["boots"]["ROLE5"]
        ha[key] = dict(R=st["R"]["ROLE5"], ci90=st["ci90"]["ROLE5"], p=float((bs < 0.8).mean()), controls=ctl,
                       R_TR5=st["R"]["TR5"], R_TRM=st["R"]["TRM"], diff_vs_TR5=diff_ci(st, "ROLE5", "TR5"), diff_vs_TRM=diff_ci(st, "ROLE5", "TRM"))
        g = st["boots"]["GATE5"]
        d_tr = diff_ci(st, "GATE5", "TR5")
        d_rand = diff_ci(st, "GATE5", "RAND")
        hb[key] = dict(R=st["R"]["GATE5"], ci90=st["ci90"]["GATE5"], p=max(float((g < 0.7).mean()), d_tr["p_le0"]), diff_vs_TR5=d_tr, diff_vs_RAND=d_rand,
                       diff_vs_PAGEM=diff_ci(st, "GATE5", "PAGEM"), diff_vs_ROLE5=diff_ci(st, "GATE5", "ROLE5"))
    for name, H in (("H81a", ha), ("H81b", hb)):
        adj = holm({k: v["p"] for k, v in H.items()})
        for k, v in H.items():
            v["p_holm"] = adj[k]
    for k, v in ha.items():
        ctl_ok = all((c is not None and c >= 0.95) for c in v["controls"].values())
        ctl_na = any(c is None for c in v["controls"].values())
        v["controls_ok"] = ctl_ok
        v["controls_not_evaluable"] = ctl_na
        v["pass"] = bool(v["R"] >= 0.9 and v["ci90"][0] >= 0.8 and v["p_holm"] <= 0.10 and (ctl_ok or ctl_na))
    for k, v in hb.items():
        v["pass"] = bool(v["R"] >= 0.8 and v["ci90"][0] >= 0.7 and v["diff_vs_TR5"]["diff"] >= 0.3 and v["diff_vs_TR5"]["ci90"][0] > 0 and v["p_holm"] <= 0.10 and v["diff_vs_RAND"]["diff"] >= 0.2)
    ser = lambda H: {"|".join(map(str, k)): v for k, v in H.items()}
    res["H81a"] = dict(cells=ser(ha), verdict=("FIX_HOLDS" if ha and all(v["pass"] for v in ha.values()) else ("PARTIAL" if any(v["pass"] for v in ha.values()) else "NOT_HOLDING" if ha else "NO_TESTABLE_CELLS")),
                       passing=[("|".join(map(str, k))) for k, v in ha.items() if v["pass"]], failing=[("|".join(map(str, k))) for k, v in ha.items() if not v["pass"]])
    res["H81b"] = dict(cells=ser(hb), verdict=("GATE_WORKS" if hb and all(v["pass"] for v in hb.values()) else ("PARTIAL" if any(v["pass"] for v in hb.values()) else "NOT_WORKING" if hb else "NO_TESTABLE_CELLS")),
                       passing=[("|".join(map(str, k))) for k, v in hb.items() if v["pass"]], failing=[("|".join(map(str, k))) for k, v in hb.items() if not v["pass"]])
    # ------------------------------------------------------------------ secondary: per-group profile
    for key, st in stats.items():
        if any(a.startswith("G") and a[1:].isdigit() for a in st["R"]):
            res["per_group_oracle"] = {"|".join(map(str, key)): dict(R={a: st["R"][a] for a in st["R"] if a.startswith("G") and a[1:].isdigit() and a != "GATE5"},
                                                                  ci90={a: st["ci90"][a] for a in st["R"] if a.startswith("G") and a[1:].isdigit() and a != "GATE5"},
                                                                  R_TR5=st["R"]["TR5"], R_ORACLE=st["R"]["ORACLE"])}
    Path(outp + ".json").write_text(json.dumps(res, indent=1, default=float))
    # text table
    L_ = []
    L_.append(f"rows {len(rows)}  recompute mismatches {mism}")
    L_.append("cell | n | FULL | testable | " + " | ".join(f"R({a}) [CI] share" for a in ARMS if a not in ("FULL", "ZERO")) + " | ZERO")
    for k, c in res["cells"].items():
        parts = []
        for a in ARMS:
            if a in ("FULL", "ZERO") or a not in c["R"]:
                continue
            parts.append(f"{c['R'][a]:.2f} [{c['ci90'][a][0]:.2f},{c['ci90'][a][1]:.2f}] {c['replay_share'][a]:.3f}")
        L_.append(f"{k} | {c['n']} | {c['full_follow']:.2f} | {c['testable']} | " + " | ".join(parts) + f" | {c['R'].get('ZERO', float('nan')):.2f}")
    L_.append(f"H81a {res['H81a']['verdict']} passing {res['H81a']['passing']} failing {res['H81a']['failing']}")
    L_.append(f"H81b {res['H81b']['verdict']} passing {res['H81b']['passing']} failing {res['H81b']['failing']}")
    Path(outp + ".txt").write_text("\n".join(L_) + "\n")
    print("\n".join(L_))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
