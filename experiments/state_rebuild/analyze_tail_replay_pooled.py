"""NLB-80 registered analysis (rules written as code before any scored job).  Registration: registration record 'NLB-80 pre-registration (copied at launch)' + 'implementation conventions'.
Inputs: scale results (q08b, q2b, q27b, q35m; draws 1-3) and NLB-30's own fp32 results for q4b / q9b (draws 1-2 results dir, draw 3 rep3 results dir; read only).
 R(arm) = follow(arm) / follow(FULL), item-paired; 90 % CI = 5th-95th percentile of 2,000 bootstrap resamples over contexts (seed 20261216), draws pooled; follow flags recomputed from the stored reply text.
 Testable: FULL >= 0.8 on the 16-context draw-1 screen and >= 0.7 over the pooled run; L* = largest testable L >= 8K.
 H80 per primary model (q27b, q35m) at L*: STORE_LOSS if R(TR5) <= 0.5, CI upper <= 0.6, KEY R(TR5) >= 0.9; RELAY if R(TR5) >= 0.85, CI lower >= 0.75; else GRADED.  Holm over the 2 models (alpha 0.10;
 one-sided bootstrap p: share of resamples with R >= 0.6 for STORE_LOSS, <= 0.75 for RELAY).  LOSS_AT_SCALE if both STORE_LOSS, RELAY_AT_SCALE if both RELAY, else per model.
 Secondary (descriptive): scale curve at 8K (OLS of logit R(TR5) on log10 parameters, 0.8B..27B dense, context bootstrap; 35B-A3B apart), R vs L, K128, HT5 recovery, DS donor share, language of non-following TR5 replies.
Usage: python analyze_tail_replay_pooled.py <out_json> [--scale-res DIR] [--n30-res DIR] [--rep3-res DIR]"""
from __future__ import annotations
from hybridmem import paths
import json, sys, glob, collections, argparse
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import large_models as SM
import rebuild_prompts as D

NB, SEEDB = 2000, 20261216
ROOT = paths.REBUILD_RUN
SCR = "results/state_rebuild/"
ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--scale-res", default=SCR + "tail_replay_large/results")
ap.add_argument("--n30-res", default=SCR + "tail_replay/results"); ap.add_argument("--rep3-res", default=SCR + "tail_replay_draw3/results")
a = ap.parse_args()
PRIMARY = ["q27b", "q35m"]
DENSE = ["q08b", "q2b", "q4b", "q9b", "q27b"]


def item_codes():
    code = {}
    for root in [ROOT / "items_scale", ROOT / "items_scale3", ROOT / "items", ROOT / "items_rep3"]:
        for p in sorted(root.glob("*/items.json")):
            for c in json.load(open(p))["contexts"]:
                code[c["cid"]] = c["code"]
    return code


def load(dirs_models):
    rows = {}
    for d, models in dirs_models:
        for f in sorted(glob.glob(d + "/*_d*_L*_*.jsonl")):
            for line in open(f):
                r = json.loads(line)
                if r["model"] in models:
                    rows[r["cid"]] = r
    return rows


def screens(dirs):
    sc = {}
    for d in dirs:
        for f in glob.glob(d + "/screen_*.json"):
            s = json.load(open(f))
            sc[(s["model"], s["instr"], s["L"])] = s
    return sc


def boot(fa, ff, idx_list):
    return np.array([fa[i].mean() / ff[i].mean() if ff[i].mean() > 0 else np.nan for i in idx_list])


def holm(ps):
    ps = np.array(ps); order = np.argsort(ps); m = len(ps); adj = np.empty(m); run = 0.0
    for rank, i in enumerate(order):
        run = max(run, (m - rank) * ps[i]); adj[i] = min(1.0, run)
    return adj


def main():
    code = item_codes()
    rows = load([(a.scale_res, set(SM.ALL_KEYS)), (a.n30_res, {"q4b", "q9b"}), (a.rep3_res, {"q4b", "q9b"})])
    sc = screens([a.scale_res, a.n30_res])
    cells = collections.defaultdict(list)
    mism = 0
    for cid, r in rows.items():
        r["fl"] = {}
        for arm, x in r["arms"].items():
            v = D.follow(r["instr"], r["lang"], code.get(cid), x["text"], x["hit_eos"])
            mism += int(v != x["follow"])
            r["fl"][arm] = bool(v)
        cells[(r["model"], r["instr"], r["L"])].append(r)
    rng = np.random.default_rng(SEEDB)
    res = dict(n_rows=len(rows), label_mismatch_stored_vs_recomputed=mism, cells={}, seed=SEEDB, n_boot=NB)
    boots = {}
    for key in sorted(cells):
        mk, instr, L = key
        if instr == "END":
            continue
        rs = sorted(cells[key], key=lambda r: r["cid"])
        n = len(rs)
        ff = np.array([r["fl"]["FULL"] for r in rs], float)
        idx_list = [rng.integers(0, n, n) for _ in range(NB)]
        s = sc.get((mk, instr, L))
        cell = dict(n=n, full=float(ff.mean()), screen_full=None if s is None else s["full_follow"], arms={}, per_draw={})
        cell["testable"] = bool((s is None or s["testable"]) and ff.mean() >= 0.7)
        draws = sorted({r["draw"] for r in rs}); cell["draws"] = draws
        for arm in ("ZERO", "TR5", "K128", "HT5"):
            if not all(arm in r["fl"] for r in rs):
                continue
            fa = np.array([r["fl"][arm] for r in rs], float)
            Rb = boot(fa, ff, idx_list)
            R = fa.mean() / ff.mean() if ff.mean() > 0 else float("nan")
            pdraw = {}
            for d in draws:
                m = np.array([r["draw"] == d for r in rs])
                pdraw[d] = float(fa[m].mean() / ff[m].mean()) if ff[m].mean() > 0 else None
            cell["arms"][arm] = dict(follow=float(fa.mean()), R=float(R), ci90=[float(np.nanpercentile(Rb, 5)), float(np.nanpercentile(Rb, 95))],
                                     p_R_ge_0p6=float(np.nanmean(Rb >= 0.6)), p_R_le_0p75=float(np.nanmean(Rb <= 0.75)), per_draw=pdraw)
            boots[(mk, instr, L, arm)] = (fa, ff, idx_list)
        if instr == "LANG":
            if all("DS" in r["arms"] for r in rs):
                cell["DS_donor_share"] = float(np.mean([D.lang_is(r["arms"]["DS"]["text"], r["arms"]["DS"]["donor"]) for r in rs]))
            lab = collections.Counter()
            for r in rs:
                if "TR5" in r["fl"] and not r["fl"]["TR5"]:
                    lab[r["arms"]["TR5"]["labels"]["pub29"]] += 1
            cell["TR5_nonfollow_label_pub29"] = dict(lab)
            by = {}
            for dl in D.LANGS:
                m = np.array([r["lang"] == dl for r in rs])
                if m.any() and "TR5" in rs[0]["fl"] and ff[m].mean() > 0:
                    by[dl] = float(np.mean([rs[i]["fl"]["TR5"] for i in np.where(m)[0]]) / ff[m].mean())
            cell["TR5_by_lang"] = by
        res["cells"][f"{mk}|{instr}|{L}"] = cell
    # ---------------- H80
    h = {}
    for mk in PRIMARY:
        Ls = [L for L in D.DISTANCES if L >= 8000 and res["cells"].get(f"{mk}|LANG|{L}", {}).get("testable")]
        if not Ls:
            h[mk] = dict(label="UNTESTABLE", note="no testable LANG cell at L >= 8K")
            continue
        Ls_ = max(Ls)
        c = res["cells"][f"{mk}|LANG|{Ls_}"]; t = c["arms"]["TR5"]; k = res["cells"].get(f"{mk}|KEY|{Ls_}")
        kR = k["arms"]["TR5"]["R"] if k and k["testable"] and "TR5" in k["arms"] else None
        h[mk] = dict(L_star=Ls_, R=t["R"], ci90=t["ci90"], per_draw=t["per_draw"], full=c["full"], key_R_TR5=kR, key_full=None if k is None else k["full"], p_sl=t["p_R_ge_0p6"], p_rs=t["p_R_le_0p75"],
                     raw_store_loss=bool(t["R"] <= 0.5 and t["ci90"][1] <= 0.6 and kR is not None and kR >= 0.9), raw_relay=bool(t["R"] >= 0.85 and t["ci90"][0] >= 0.75),
                     HT5_R=c["arms"]["HT5"]["R"], K128_R=c["arms"]["K128"]["R"], ZERO_R=c["arms"]["ZERO"]["R"])
    ms = [m for m in PRIMARY if "L_star" in h[m]]
    if ms:
        hs, hr = holm([h[m]["p_sl"] for m in ms]), holm([h[m]["p_rs"] for m in ms])
        for i, m in enumerate(ms):
            h[m]["holm_p_sl"], h[m]["holm_p_rs"] = float(hs[i]), float(hr[i])
            h[m]["label"] = "STORE_LOSS" if (h[m]["raw_store_loss"] and hs[i] <= 0.10) else ("RELAY" if (h[m]["raw_relay"] and hr[i] <= 0.10) else "GRADED")
    labs = [h[m]["label"] for m in PRIMARY]
    verdict = "LOSS_AT_SCALE" if labs == ["STORE_LOSS"] * 2 else ("RELAY_AT_SCALE" if labs == ["RELAY"] * 2 else "MIXED_OR_GRADED (per model: " + ", ".join(f"{m}={h[m]['label']}" for m in PRIMARY) + ")")
    res["H80"] = dict(per_model=h, verdict=verdict)
    # ---------------- scale curve at 8K (dense ladder)
    def logit(x):
        x = min(max(x, 0.02), 0.98)
        return np.log(x / (1 - x))
    curve = {}
    pts = [(mk, SM.PARAMS_B[mk]) for mk in DENSE if f"{mk}|LANG|8000" in res["cells"] and res["cells"][f"{mk}|LANG|8000"]["testable"] and "TR5" in res["cells"][f"{mk}|LANG|8000"]["arms"]]
    curve["models_used"] = [p[0] for p in pts]
    curve["R_TR5_8K"] = {mk: res["cells"][f"{mk}|LANG|8000"]["arms"]["TR5"]["R"] for mk, _ in pts}
    curve["untestable_at_8K"] = [mk for mk in DENSE if mk not in curve["models_used"]]
    if len(pts) >= 3:
        x = np.log10([p[1] for p in pts])
        slope = lambda ys: np.polyfit(x, ys, 1)[0]
        s0 = slope([logit(curve["R_TR5_8K"][mk]) for mk, _ in pts])
        sl = []
        for b in range(NB):
            ys = []
            for mk, _ in pts:
                fa, ff, il = boots[(mk, "LANG", 8000, "TR5")]
                ys.append(logit(boots_R(fa, ff, il[b])))
            sl.append(slope(ys))
        curve.update(slope_logitR_per_log10B=float(s0), slope_ci90=[float(np.percentile(sl, 5)), float(np.percentile(sl, 95))], loss_shrinks_with_size=bool(np.percentile(sl, 5) > 0),
                     note="logit R clipped to [0.02, 0.98]; bootstrap over contexts within each model cell; 35B-A3B excluded (MoE, 3B active)")
    res["scale_curve"] = curve
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res["H80"], indent=1)); print(json.dumps(res["scale_curve"], indent=1))
    for k, c in res["cells"].items():
        s = " ".join(f"{x}:{v['R']:.2f}[{v['ci90'][0]:.2f},{v['ci90'][1]:.2f}]" for x, v in c["arms"].items())
        print(f"{k:18s} n={c['n']:3d} FULL={c['full']:.2f} screen={c['screen_full']} testable={c['testable']} draws={c['draws']} {s}")
    print("label mismatches", mism)


def boots_R(fa, ff, idx):
    d = ff[idx].mean()
    return fa[idx].mean() / d if d > 0 else 0.0


main()
