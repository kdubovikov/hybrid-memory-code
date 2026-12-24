"""NLB-30 analysis (registered rules written as code).  Reads results/*.jsonl (one line per context, arms dict), recomputes every follow label from the stored reply text
(independent recompute; compares with the stored label), and applies the registration:
 retention R(arm) = follow(arm) / follow(FULL), item-paired, per model x instruction x L; 90 % bootstrap CI (2,000 resamples over contexts, seed 20261213), draws pooled
 after checking same-side labels; testability: FULL >= 0.8 on the 16-context screen (screen file) and >= 0.7 in the main run (pooled);
 H30 on LANG / TR5 at L* = largest testable L >= 8K per model: STORE_LOSS if R <= 0.5 with CI upper <= 0.6 in >= 2 of 3 models with KEY R(TR5) >= 0.9 there;
 RELAY_SAFE if R >= 0.85 with CI lower >= 0.75 in >= 2 of 3; else GRADED.  Per-model labels Holm-adjusted over the 3 models (alpha 0.10, one-sided bootstrap p).
Usage: python analyze.py <results_dir> <out_json> [--draws 1,2]"""
from __future__ import annotations
import json, sys, glob, collections
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D

NB, SEEDB = 2000, 20261213
MODELS = ["q4b", "q9b", "olmo"]


def load(res_dir):
    rows = {}
    for f in sorted(glob.glob(str(Path(res_dir) / "*_d*_L*_*.jsonl"))):
        for line in open(f):
            r = json.loads(line)
            rows[r["cid"]] = r
    return rows


def recompute(r):
    """follow flags recomputed from stored text; returns {arm: bool}, mismatch count against the stored flag"""
    meta_code = None
    out, mism = {}, 0
    for arm, x in r["arms"].items():
        code = r.get("code")
        v = D.follow(r["instr"], r["lang"], code, x["text"], x["hit_eos"])
        out[arm] = v
        mism += int(v != x["follow"])
    return out, mism


def boot_R(fa, ff, rng, idx_list):
    """fa, ff: 0/1 arrays over contexts; returns bootstrap R draws"""
    n = len(ff)
    out = []
    for idx in idx_list:
        d = ff[idx].mean()
        out.append(fa[idx].mean() / d if d > 0 else np.nan)
    return np.array(out)


def holm(ps, alpha=0.10):
    order = np.argsort(ps)
    m = len(ps)
    adj = np.empty(m)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def main(res_dir, out_json, draws=(1, 2)):
    rows = load(res_dir)
    # attach codes (KEY) from the item table
    code_of = {}
    for mk in MODELS:
        p = D.ROOT / "items" / mk / "items.json"
        if p.exists():
            for c in json.load(open(p))["contexts"]:
                code_of[c["cid"]] = c["code"]
    cells = collections.defaultdict(list)
    mism_total = 0
    for cid, r in rows.items():
        if r["draw"] not in draws:
            continue
        r["code"] = code_of.get(cid)
        fl, mm = recompute(r)
        mism_total += mm
        r["fl"] = fl
        cells[(r["model"], r["instr"], r["L"])].append(r)
    screens = {}
    for f in glob.glob(str(Path(res_dir) / "screen_*.json")):
        s = json.load(open(f))
        screens[(s["model"], s["instr"], s["L"])] = s
    rng = np.random.default_rng(SEEDB)
    res = dict(n_rows=len(rows), label_mismatch_stored_vs_recomputed=mism_total, cells={})
    arms_all = ["ZERO", "TR5", "TR10", "K128", "HT5"]
    for key in sorted(cells):
        mk, instr, L = key
        rs = sorted(cells[key], key=lambda r: r["cid"])
        n = len(rs)
        ff = np.array([r["fl"]["FULL"] for r in rs], float) if all("FULL" in r["fl"] for r in rs) else None
        if ff is None:
            continue
        ff_rate = ff.mean()
        if instr == "END":
            nc = np.array([r["arms"]["FULL"]["hit_eos"] for r in rs])
            ff_rate = ff[nc].mean() if nc.any() else 0.0
        idx_list = [rng.integers(0, n, n) for _ in range(NB)]
        cl = [(r["draw"], r["j"]) for r in rs]
        ucl = sorted(set(cl))
        cl_idx = np.array([ucl.index(c) for c in cl])
        cidx_list = []
        for _ in range(NB):
            pick = rng.integers(0, len(ucl), len(ucl))
            cidx_list.append(np.concatenate([np.where(cl_idx == p)[0] for p in pick]))
        cell = dict(n=n, full=float(ff_rate), per_draw={}, arms={})
        sc = screens.get(key)
        cell["screen_full"] = sc["full_follow"] if sc else None
        cell["testable"] = bool((sc is None or sc["testable"]) and ff_rate >= 0.7)
        for d in draws:
            m = np.array([r["draw"] == d for r in rs])
            if m.sum():
                cell["per_draw"][d] = dict(n=int(m.sum()), full=float(ff[m].mean()))
        for arm in arms_all + ["DS"]:
            if not all(arm in r["fl"] for r in rs):
                continue
            if arm == "DS":
                fa = np.array([D.lang_is(r["arms"]["DS"]["text"], r["arms"]["DS"]["donor"]) for r in rs], float)
                cell["arms"]["DS"] = dict(donor_share=float(fa.mean()), host_follow=float(np.mean([r["fl"]["DS"] for r in rs])))
                continue
            fa = np.array([r["fl"][arm] for r in rs], float)
            ffa, ilist, clist = ff, idx_list, cidx_list
            if instr == "END":      # registered: replies that hit the cap are counted and excluded; pair on contexts where FULL and the arm both ended with EOS
                keep = np.array([r["arms"][arm]["hit_eos"] and r["arms"]["FULL"]["hit_eos"] for r in rs])
                kidx = np.where(keep)[0]
                if len(kidx) == 0:
                    continue
                fa, ffa = fa[kidx], ff[kidx]
                ilist = [rng.integers(0, len(kidx), len(kidx)) for _ in range(NB)]
                pos = {int(v): i for i, v in enumerate(kidx)}
                clist = []
                for idx in cidx_list:
                    clist.append(np.array([pos[int(v)] for v in idx if int(v) in pos], dtype=int))
            Rb = boot_R(fa, ffa, rng, ilist)
            Rc = boot_R(fa, ffa, rng, clist)
            R = fa.mean() / ffa.mean() if ffa.mean() > 0 else float("nan")
            a_ = dict(follow=float(fa.mean()), R=float(R), ci90=[float(np.nanpercentile(Rb, 5)), float(np.nanpercentile(Rb, 95))],
                      ci90_cluster=[float(np.nanpercentile(Rc, 5)), float(np.nanpercentile(Rc, 95))],
                      p_R_ge_0p6=float(np.nanmean(Rb >= 0.6)), p_R_le_0p75=float(np.nanmean(Rb <= 0.75)), per_draw={})
            for d in draws:
                m = np.array([r["draw"] == d for r in rs])
                if instr == "END":
                    m = m[kidx]
                    ffm = ffa
                else:
                    ffm = ff
                if m.sum() and ffm[m].mean() > 0:
                    a_["per_draw"][d] = float(fa[m].mean() / ffm[m].mean())
            cell["arms"][arm] = a_
        if instr == "END":
            cell["cap_hits"] = {arm: int(sum(not r["arms"][arm]["hit_eos"] for r in rs)) for arm in rs[0]["arms"]}
        res["cells"]["|".join(map(str, key))] = cell
    # ---- H30
    h = {}
    for mk in MODELS:
        Ls = [L for L in D.DISTANCES if L >= 8000 and f"{mk}|LANG|{L}" in res["cells"] and res["cells"][f"{mk}|LANG|{L}"]["testable"]]
        if not Ls:
            h[mk] = dict(status="UNTESTABLE (no testable LANG cell >= 8K)")
            continue
        Ls_ = max(Ls)
        c = res["cells"][f"{mk}|LANG|{Ls_}"]
        t = c["arms"].get("TR5")
        kc = res["cells"].get(f"{mk}|KEY|{Ls_}")
        kR = kc["arms"]["TR5"]["R"] if kc and kc["testable"] and "TR5" in kc["arms"] else None
        sd = {d: v for d, v in t["per_draw"].items()}
        cat = lambda x: 0 if x <= 0.5 else (2 if x >= 0.85 else 1)
        same_side = len({cat(v) for v in sd.values()}) <= 1
        h[mk] = dict(L_star=Ls_, R=t["R"], ci90=t["ci90"], ci90_cluster=t["ci90_cluster"], per_draw=sd, draws_same_side=same_side, key_R_TR5=kR, full=c["full"],
                     p_sl=t["p_R_ge_0p6"], p_rs=t["p_R_le_0p75"],
                     raw_store_loss=bool(t["R"] <= 0.5 and t["ci90"][1] <= 0.6), raw_relay_safe=bool(t["R"] >= 0.85 and t["ci90"][0] >= 0.75))
    ms = [m for m in MODELS if "L_star" in h[m]]
    if ms:
        ps_sl = holm(np.array([h[m]["p_sl"] for m in ms]))
        ps_rs = holm(np.array([h[m]["p_rs"] for m in ms]))
        for i, m in enumerate(ms):
            h[m]["holm_p_sl"], h[m]["holm_p_rs"] = float(ps_sl[i]), float(ps_rs[i])
            h[m]["store_loss"] = bool(h[m]["raw_store_loss"] and h[m]["holm_p_sl"] <= 0.10 and h[m]["key_R_TR5"] is not None and h[m]["key_R_TR5"] >= 0.9)
            h[m]["relay_safe"] = bool(h[m]["raw_relay_safe"] and h[m]["holm_p_rs"] <= 0.10)
    nsl = sum(h[m].get("store_loss", False) for m in MODELS)
    nrs = sum(h[m].get("relay_safe", False) for m in MODELS)
    res["H30"] = dict(per_model=h, n_store_loss=nsl, n_relay_safe=nrs, verdict="STORE_LOSS" if nsl >= 2 else ("RELAY_SAFE" if nrs >= 2 else "GRADED"),
                      n_models_evaluable=len(ms))
    Path(out_json).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["H30"], indent=1))
    for k, c in res["cells"].items():
        s = " ".join(f"{a}:{v['R']:.2f}[{v['ci90'][0]:.2f},{v['ci90'][1]:.2f}]" for a, v in c["arms"].items() if "R" in v)
        ds = f" DS:{c['arms']['DS']['donor_share']:.2f}" if "DS" in c["arms"] else ""
        print(f"{k:22s} n={c['n']:3d} FULL={c['full']:.2f} testable={c['testable']} {s}{ds}")


if __name__ == "__main__":
    dr = tuple(int(x) for x in sys.argv[sys.argv.index("--draws") + 1].split(",")) if "--draws" in sys.argv else (1, 2)
    main(sys.argv[1], sys.argv[2], dr)
