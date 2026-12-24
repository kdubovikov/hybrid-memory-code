"""Analysis of the masked state swap in the Gated DeltaNet and DeltaNet ladders (Section 4, Figure 2): `scored` computes R(n), `ea` the key survival and read share of `tab:storage`.

pub38 ZK4 analysis.  Subcommands:
  known   : merge the screen's prior-known lists of the five DeltaNet models into results/masked_state_swap_deltarule/known_dn.json (intersection) and print per-split counts.
  screen  : print the unscored screen summary and the go criteria S-a ... S-e of [record ZK4, not released] section 2.
  scored  : the registered analysis (section 3): facts (Q1, GDN reproduction, family comparison), placement, topic (Q3); writes an_scored.json and an_scored.txt.
  ea      : readout 2, visible and hidden arms (descriptive); writes an_ea.json and an_ea.txt.
Seeds: bootstrap 38499 (2,000 resamples)."""
from hybridmem import paths
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = paths.RESULTS / "masked_state_swap_deltarule"
LAD = {"dn": ["d13", "d241", "d121", "d61", "d31"], "gdn": ["g13", "h241", "h121", "h61", "h31"]}
NSOFT = {"d13": 0, "d241": 1, "d121": 2, "d61": 4, "d31": 8, "g13": 0, "h241": 1, "h121": 2, "h61": 4, "h31": 8}
BOOT, BSEED = 2000, 38499
TH_EVICT, TH_KEEP = 0.25, 0.50
GATE = 1.0
ZJ3_POOLED = {1: 0.63, 2: 0.39, 4: 0.19, 8: 0.11}
PRIM_T = [1, 2, 3]            # gap indices 128 / 512 / 1,024 of GAPS_T = [0, 128, 512, 1024]
TOPICS = ["cooking", "football", "astronomy", "medicine", "sailing", "music", "banking", "gardening", "aviation", "chess"]
L = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s); L.append(s)


def ci(x, q=(2.5, 97.5)):
    return [round(float(np.percentile(x, q[0])), 4), round(float(np.percentile(x, q[1])), 4)]


def boot_idx(n, seed=BSEED, B=BOOT):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def load(kind, tag, draw):
    f = OUT / f"{kind}_{tag}_{draw}.json"
    if not f.exists():
        return None
    return dict(meta=json.load(open(f)), **{k: v for k, v in np.load(OUT / f"{kind}_{tag}_{draw}.npz").items()})


def fact_m(x):
    cn = x["meta"]["conds"]; LG = x["LG"]
    return {c: LG[:, :, k, 0] - LG[:, :, k, 1] for k, c in enumerate(cn)}          # [items, gaps]


def topic_m(x):
    """m_T = lm_donor - lm_host per cond: [rows, gaps]; rows aggregated to pairs (consecutive rows a, b) by the caller."""
    cn = x["meta"]["conds"]; LG = x["LG"]; rows = x["meta"]["rows"]
    hi = np.array([r["host_idx"] for r in rows]); di = np.array([r["donor_idx"] for r in rows])
    r_ = np.arange(len(rows))
    out = {c: LG[r_, :, k, :][r_, :, di] - LG[r_, :, k, :][r_, :, hi] for k, c in enumerate(cn)}
    return out, LG, cn, hi, di


def pairs_mean(a):
    return a.reshape(a.shape[0] // 2, 2, *a.shape[1:]).mean(1)


# ====================================================================================================================== known / screen
def known():
    from hybridmem import softmax_ladder as J
    sets = {}
    for t in LAD["dn"]:
        f = OUT / f"screen_{t}.json"
        if f.exists():
            sets[t] = {tuple(x) for x in json.load(open(f))["known"]}
    allk = set.intersection(*sets.values())
    F = J.pool_facts(); SP = J.split_pool(F)
    cnt = {k: sum((f[0], f[1]) in allk for f in SP[k]) for k in SP}
    json.dump({"tags": sorted(sets), "all_known": sorted(allk), "n_known": {t: len(v) for t, v in sets.items()}, "counts_by_split": cnt}, open(OUT / "known_dn.json", "w"), indent=1)
    print("n known", {t: len(v) for t, v in sets.items()}, "| intersection", len(allk), "| by split", cnt)


def screen():
    tags = ["d13", "d241", "d121", "d61", "d31", "g13"]
    for t in tags:
        f = OUT / f"screen_{t}.json"
        if not f.exists():
            print(t, "MISSING"); continue
        s = json.load(open(f)); z = np.load(OUT / f"screen_{t}.npz")
        cn = s["fact_conds"]; LG = z["LG"]
        mm = LG[:, 0, :, 0] - LG[:, 0, :, 1]
        row = {c: round(float(mm[:, cn.index(c)].mean()), 2) for c in cn}
        print(f"{t}: softmax {s['softmax_layers']} lin {s['n_linear']} conv {s['conv_backend']} known {len(s['known'])} fact items {mm.shape[0]}: margins {row}")
        print(f"   E_vis = m(vis_id)-m(vis_sw) {row['vis_id']-row['vis_sw']:+.2f}   E_hid {row['hid_id']-row['hid_sw']:+.2f}   C_hid(rswm) {row['hid_rswm']-row['hid_sw']:+.2f}  hide cost {row['vis_id']-row['hid_id']:+.2f}")
        ch = s["checks"]["fact_items"]
        print("   checks facts:", {k: max(c.get(k, 0.0) for c in ch) for k in ("plain_vs_seg", "lam1", "empty_hide", "hid_vs_vis", "subset_all_vs_all", "empty_subset_vs_visible", "hide_changes_logits")})
        ct = s["checks"]["topic_items"]
        print("   checks topic:", {k: max(c.get(k, 0.0) for c in ct) for k in ("plain_vs_seg", "lam1", "empty_hide", "hid_vs_vis")})
        cnT = s["topic_conds"]; TL = z["TLG"]; rows = s["topic_rows"]; gT = s["topic_gaps"]
        hi = np.array([r["host_idx"] for r in rows]); di = np.array([r["donor_idx"] for r in rows]); r_ = np.arange(len(rows))
        lm = lambda c, gi: TL[r_, gi, cnT.index(c), :]                       # noqa: E731
        for gi, g in enumerate(gT):
            acc = float((lm("vis_id", gi).argmax(1) == hi).mean())
            mT = lambda c: float((lm(c, gi)[r_, di] - lm(c, gi)[r_, hi]).mean())   # noqa: E731
            print(f"   topic gap {g}: vis own-passage acc {acc:.2f}  m_T vis_id {mT('vis_id'):+.2f} vis_sw {mT('vis_sw'):+.2f} hid_id {mT('hid_id'):+.2f} hid_sw {mT('hid_sw'):+.2f} hid_rswm {mT('hid_rswm'):+.2f} hid_dist {mT('hid_dist'):+.2f}")
    # go criteria
    if (OUT / "screen_d13.json").exists():
        s = json.load(open(OUT / "screen_d13.json")); z = np.load(OUT / "screen_d13.npz"); cn = s["fact_conds"]
        mm = z["LG"][:, 0, :, 0] - z["LG"][:, 0, :, 1]
        print("S-b d13 E_vis >= 1.0:", bool(mm[:, cn.index("vis_id")].mean() - mm[:, cn.index("vis_sw")].mean() >= 1.0))
    for t in ("d13", "g13"):
        f = OUT / f"screen_{t}.json"
        if not f.exists():
            continue
        s = json.load(open(f)); z = np.load(OUT / f"screen_{t}.npz"); cnT = s["topic_conds"]; TL = z["TLG"]; rows = s["topic_rows"]; gT = s["topic_gaps"]
        hi = np.array([r["host_idx"] for r in rows]); di = np.array([r["donor_idx"] for r in rows]); r_ = np.arange(len(rows))
        g128, g0 = gT.index(128), gT.index(0)
        acc = float((TL[r_, g128, cnT.index("vis_id"), :].argmax(1) == hi).mean())
        d0 = float(np.mean([(TL[r_, g0, cnT.index("hid_sw"), :][r_, di] - TL[r_, g0, cnT.index("hid_sw"), :][r_, hi]) - (TL[r_, g0, cnT.index("hid_id"), :][r_, di] - TL[r_, g0, cnT.index("hid_id"), :][r_, hi])]))
        print(f"S-d {t}: acc(gap128) {acc:.2f} >= 0.6: {acc >= 0.6}; mean m_T(hid_sw)-m_T(hid_id) at gap 0 {d0:+.2f} > 0: {d0 > 0}")


# ====================================================================================================================== facts / placement / topic
def classify(R):
    return "EVICTED" if R < TH_EVICT else ("RETAINED" if R >= TH_KEEP else "PARTIAL")


def fact_verdict(Rpt, gate):
    if not gate:
        return "NOT-TESTABLE"
    c = {r: classify(Rpt[r]) for r in (1, 2, 4, 8)}
    if c[8] == "RETAINED":
        return "NO-EVICTION"
    if all(v == "EVICTED" for v in c.values()):
        return "STEP"
    if c[1] != "EVICTED" and c[8] == "EVICTED":
        return "GRADUAL"
    return "MIXED"


def stats_facts(x):
    """primary quantities average the gaps 128 / 512 / 1,024 (registered); gap 0 (Addendum A1) is reported separately as *_g0."""
    M = fact_m(x)
    gaps = x["meta"]["gaps"]
    PG = [i for i, g in enumerate(gaps) if g != 0]
    g0 = gaps.index(0) if 0 in gaps else None
    g = lambda a: a[:, PG].mean(1)   # noqa: E731
    o = {"C_hid": g(M["hid_rswm"] - M["hid_sw"]), "C_hid_rsw": g(M["hid_rsw"] - M["hid_sw"]), "C_vis": g(M["vis_rswm"] - M["vis_sw"]), "C_vis_rsw": g(M["vis_rsw"] - M["vis_sw"]),
         "hide_cost": g(M["vis_id"] - M["hid_id"]), "pctx_vis": g((M["vis_id"] > 0).astype(float)), "pctx_hid": g((M["hid_id"] > 0).astype(float)), "pctx_dist_hid": g((M["hid_dist"] > 0).astype(float))}
    if g0 is not None:
        o["C_hid_g0"] = (M["hid_rswm"] - M["hid_sw"])[:, g0]; o["C_hid_rsw_g0"] = (M["hid_rsw"] - M["hid_sw"])[:, g0]; o["C_vis_g0"] = (M["vis_rswm"] - M["vis_sw"])[:, g0]
        o["hide_cost_g0"] = (M["vis_id"] - M["hid_id"])[:, g0]; o["pctx_vis_g0"] = (M["vis_id"] > 0).astype(float)[:, g0]
    for c in x["meta"]["conds"]:
        if c.startswith("hb_") and c.endswith("_rswm"):
            nm = c[:-5]
            o[f"C_{nm}"] = g(M[c] - M[nm + "_sw"]); o[f"C_{nm}_rsw"] = g(M[nm + "_rsw"] - M[nm + "_sw"]); o[f"hide_{nm}"] = g(M["vis_id"] - M[nm + "_id"])
    return o


def ladder_facts(D, tags, idx):
    """D: {tag: stats}; returns per-model dict and the verdict (ratio to the pure model, paired bootstrap)."""
    res = {"models": {}}
    base = D[tags[0]]["C_hid"]
    res["gate_pure"] = bool(base.mean() >= GATE and ci(base[idx].mean(1))[0] > 0)
    Rpt = {}
    for t in tags:
        st = D[t]
        r = {k: {"mean": round(float(v.mean()), 4), "ci": ci(v[idx].mean(1))} for k, v in st.items() if not k.startswith(("C_hb", "hide_hb"))}
        if t != tags[0]:
            R = float(st["C_hid"].mean() / base.mean())
            r["R_hid"] = {"mean": round(R, 4), "ci": ci(st["C_hid"][idx].mean(1) / base[idx].mean(1)), "class": classify(R)}
            r["R_vis"] = {"mean": round(float(st["C_vis"].mean() / base.mean()) if False else float(st["C_vis"].mean() / D[tags[0]]["C_vis"].mean()), 4)}
            r["R_hid_rsw"] = {"mean": round(float(st["C_hid_rsw"].mean() / D[tags[0]]["C_hid_rsw"].mean()), 4)}
            Rpt[NSOFT[t]] = R
        res["models"][t] = r
    res["verdict"] = fact_verdict(Rpt, res["gate_pure"]) if all(k in Rpt for k in (1, 2, 4, 8)) else "INCOMPLETE"
    res["R"] = {k: round(v, 4) for k, v in Rpt.items()}
    return res


def placement(D, tags, idx):
    """per hybrid with >= 2 softmax layers: C_B for each subset, pairs (e, l) and (a, b), registered labels."""
    out = {}
    base = D[tags[0]]["C_hid"].mean()
    for t in tags[1:]:
        st = D[t]
        sets = sorted(k[2:] for k in st if k.startswith("C_hb_") and not k.endswith("_rsw"))
        if not sets:
            continue
        o = {"R_B": {s: round(float(st[f"C_{s}"].mean() / base), 4) for s in sets}, "C_B": {s: {"mean": round(float(st[f"C_{s}"].mean()), 3), "ci": ci(st[f"C_{s}"][idx].mean(1))} for s in sets},
             "hide_cost": {s: round(float(st[f"hide_{s}"].mean()), 3) for s in sets}, "C_all_blind": round(float(st["C_hid"].mean()), 3), "pairs": {}}
        labs = []
        for a_, b_ in (("hb_e", "hb_l"), ("hb_a", "hb_b")):
            if a_[3:] not in sets and a_ not in sets:
                continue
            ka, kb = f"C_{a_}", f"C_{b_}"
            if ka not in st or kb not in st:
                continue
            d = st[ka] - st[kb]; mean = (st[ka].mean() + st[kb].mean()) / 2
            rel = float(d.mean() / mean) if abs(mean) > 1e-9 else float("nan")
            c_ = ci(d[idx].mean(1))
            o["pairs"][f"{a_}-{b_}"] = {"diff": round(float(d.mean()), 3), "ci": c_, "rel": round(rel, 3)}
            labs.append((abs(rel), c_[0] > 0 or c_[1] < 0))
        if labs:
            top = max(labs, key=lambda z: z[0])
            sens = bool(top[1] and top[0] >= 0.25)
            insens = all((r < 0.15) or (not sig) for r, sig in labs)
            o["label"] = "PLACEMENT-SENSITIVE" if sens else ("POSITION-INSENSITIVE" if insens else "MIXED")
        out[t] = o
    return out


def stats_topic(x):
    mT, LG, cn, hi, di = topic_m(x)
    pm = {c: pairs_mean(v) for c, v in mT.items()}                           # [pairs, gaps]
    gp = PRIM_T
    o = {"C_T": pm["hid_rswm"].shape and (pm["hid_sw"] - pm["hid_rswm"])[:, gp].mean(1), "C_T_rsw": (pm["hid_sw"] - pm["hid_rsw"])[:, gp].mean(1),
         "C_T_gap0": (pm["hid_sw"] - pm["hid_rswm"])[:, 0], "C_T_vis": (pm["vis_sw"] - pm["vis_rswm"])[:, gp].mean(1)}
    r_ = np.arange(len(hi))
    acc = np.array([[float(LG[j, gi, cn.index("vis_id"), :].argmax() == hi[j]) for gi in range(LG.shape[1])] for j in r_])         # [rows, gaps]
    o["acc_vis"] = pairs_mean(acc)[:, gp].mean(1); o["acc_vis_gap0"] = pairs_mean(acc)[:, 0]
    top = lambda c: pairs_mean(np.array([[float(LG[j, gi, cn.index(c), :].argmax() == di[j]) for gi in range(LG.shape[1])] for j in r_]))[:, gp].mean(1)   # noqa: E731
    o["donor_top_hid_sw"] = top("hid_sw"); o["donor_top_hid_dist"] = top("hid_dist"); o["donor_top_hid_id"] = top("hid_id")
    return o


def ladder_topic(D, tags, idx, fallback_ok=True, mode="primary"):
    res = {"models": {}}
    base = D[tags[0]]
    key = "C_T"
    pure_testable = base["acc_vis"].mean() >= 0.6
    gate = bool(pure_testable and base["C_T"].mean() >= GATE and ci(base["C_T"][idx].mean(1))[0] > 0)
    res["fallback_gap0"] = False
    if mode == "gap0":
        key = "C_T_gap0"
        gate = bool(base["acc_vis_gap0"].mean() >= 0.6 and base["C_T_gap0"].mean() >= GATE and ci(base["C_T_gap0"][idx].mean(1))[0] > 0)
        fallback_ok = False
    if mode == "primary" and not gate and fallback_ok and bool(base["acc_vis_gap0"].mean() >= 0.6 and base["C_T_gap0"].mean() >= GATE and ci(base["C_T_gap0"][idx].mean(1))[0] > 0):
        gate, key, res["fallback_gap0"] = True, "C_T_gap0", True
    res["gate_pure"] = gate; res["key"] = key
    accn = "acc_vis_gap0" if key == "C_T_gap0" else "acc_vis"
    rungs = []
    for t in tags:
        st = D[t]
        r = {k: {"mean": round(float(v.mean()), 4), "ci": ci(v[idx].mean(1))} for k, v in st.items()}
        if t != tags[0]:
            R = float(st[key].mean() / base[key].mean())
            testable = bool(st[accn].mean() >= 0.6)
            r["R_T"] = {"mean": round(R, 4), "ci": ci(st[key][idx].mean(1) / base[key][idx].mean(1)), "testable": testable}
            if testable:
                rungs.append((NSOFT[t], R))
        res["models"][t] = r
    res["testable_rungs"] = [k for k, _ in rungs]
    if not gate or len(rungs) < 2:
        res["verdict"] = "NOT-TESTABLE"
    else:
        rungs.sort()
        if all(R >= 0.8 for _, R in rungs):
            res["verdict"] = "STAYS"
        elif all(R < 0.5 for _, R in rungs[-2:]):
            res["verdict"] = "FALLS"
        else:
            res["verdict"] = "MIXED"
    if fallback_ok and res["fallback_gap0"]:
        res["verdict"] += " (FALLBACK-GAP0)"
    return res


def common(a, b):
    return a if a == b else "DRAW-DEPENDENT"


def scored():
    R_all = {}
    for fam in ("dn", "gdn"):
        tags = LAD[fam]
        F, T = {}, {}
        for d in ("A", "B"):
            fx = {t: load("facts", t, d) for t in tags}
            tx = {t: load("topic", t, d) for t in tags}
            F[d] = {t: stats_facts(v) for t, v in fx.items() if v is not None}
            T[d] = {t: stats_topic(v) for t, v in tx.items() if v is not None}
            if all(t in F[d] for t in tags):
                n = len(F[d][tags[0]]["C_hid"])
                idx = boot_idx(n)
                res = ladder_facts(F[d], tags, idx)
                res["placement"] = placement(F[d], tags, idx)
                R_all[(fam, "facts", d)] = res
                p(f"\n=== {fam} FACTS draw {d}: n_items {n}  gate {res['gate_pure']}  verdict {res['verdict']}  R {res['R']}")
                for t in tags:
                    m_ = res["models"][t]
                    p(f"  {t}: C_hid {m_['C_hid']['mean']:.2f} {m_['C_hid']['ci']}  C_hid_rsw {m_['C_hid_rsw']['mean']:.2f}  C_vis {m_['C_vis']['mean']:.2f}  hide {m_['hide_cost']['mean']:.2f}  Pctx vis {m_['pctx_vis']['mean']:.2f} hid {m_['pctx_hid']['mean']:.2f}"
                      + (f"  R_hid {m_['R_hid']['mean']:.3f} {m_['R_hid']['ci']} {m_['R_hid']['class']}  R_vis {m_['R_vis']['mean']:.3f}  R_hid_rsw {m_['R_hid_rsw']['mean']:.3f}" if "R_hid" in m_ else ""))
                for t, o in res["placement"].items():
                    p(f"  placement {t}: label {o.get('label')}  C_all_blind {o['C_all_blind']}  C_B { {k: v['mean'] for k, v in o['C_B'].items()} }  hide_cost {o['hide_cost']}  pairs {o['pairs']}")
                if "C_hid_g0" in F[d][tags[0]]:
                    D0 = {t: {"C_hid": st["C_hid_g0"], "C_hid_rsw": st["C_hid_rsw_g0"], "C_vis": st["C_vis_g0"], "C_vis_rsw": st["C_vis_g0"], "hide_cost": st["hide_cost_g0"], "pctx_vis": st["pctx_vis_g0"]} for t, st in F[d].items()}
                    r0 = ladder_facts(D0, tags, idx)
                    R_all[(fam, "facts0", d)] = r0
                    p(f"  [gap 0, descriptive, Addendum A1] gate {r0['gate_pure']} verdict {r0['verdict']} R {r0['R']}  C_hid { {t: round(r0['models'][t]['C_hid']['mean'], 2) for t in tags} }")
            if all(t in T[d] for t in tags):
                n = len(T[d][tags[0]]["C_T"])
                idx = boot_idx(n, seed=BSEED + 1)
                res = ladder_topic(T[d], tags, idx)
                # R_T - R_F per rung (independent resamples)
                if (fam, "facts", d) in R_all:
                    rf = R_all[(fam, "facts", d)]
                    res["R_T_minus_R_F"] = {t: round(res["models"][t]["R_T"]["mean"] - rf["models"][t]["R_hid"]["mean"], 4) for t in tags[1:]}
                R_all[(fam, "topic", d)] = res
                res0 = ladder_topic(T[d], tags, idx, mode="gap0")
                R_all[(fam, "topic0", d)] = res0
                p(f"  [topic gap 0, Addendum A1 (deciding if primary is NOT-TESTABLE)] gate {res0['gate_pure']}  verdict {res0['verdict']}  testable rungs {res0['testable_rungs']}  " + str({t: res0['models'][t]['R_T']['mean'] for t in tags[1:]}))
                if (fam, "facts0", d) in R_all and "C_T_gap0" in T[d][tags[0]]:
                    nF = len(F[d][tags[0]]["C_hid"]); iF = boot_idx(nF, seed=BSEED + 6); iT = idx
                    cmpd = {}
                    for t in tags[1:]:
                        bT = T[d][t]["C_T_gap0"][iT].mean(1) / T[d][tags[0]]["C_T_gap0"][iT].mean(1)
                        bF = F[d][t]["C_hid_g0"][iF].mean(1) / F[d][tags[0]]["C_hid_g0"][iF].mean(1)
                        cmpd[t] = {"R_T0_minus_R_F0": round(float(T[d][t]["C_T_gap0"].mean() / T[d][tags[0]]["C_T_gap0"].mean() - F[d][t]["C_hid_g0"].mean() / F[d][tags[0]]["C_hid_g0"].mean()), 4), "ci": ci(bT - bF)}
                    res0["matched_gap0_R_T_minus_R_F"] = cmpd
                    p("  matched gap 0: R_T - R_F", cmpd)
                p(f"\n=== {fam} TOPIC draw {d}: n_pairs {n}  gate {res['gate_pure']} (key {res['key']})  verdict {res['verdict']}  testable rungs {res['testable_rungs']}")
                for t in tags:
                    m_ = res["models"][t]
                    p(f"  {t}: acc_vis {m_['acc_vis']['mean']:.2f}  C_T {m_['C_T']['mean']:.2f} {m_['C_T']['ci']}  C_T_rsw {m_['C_T_rsw']['mean']:.2f}  C_T_gap0 {m_['C_T_gap0']['mean']:.2f}  donor-top hid_sw {m_['donor_top_hid_sw']['mean']:.2f} hid_dist {m_['donor_top_hid_dist']['mean']:.2f} hid_id {m_['donor_top_hid_id']['mean']:.2f}"
                      + (f"  R_T {m_['R_T']['mean']:.3f} {m_['R_T']['ci']} testable {m_['R_T']['testable']}" if "R_T" in m_ else ""))
                if "R_T_minus_R_F" in res:
                    p("  R_T - R_F", res["R_T_minus_R_F"])
        R_all[(fam, "F_stats")] = F
    # verdicts
    p("\n=== VERDICTS")
    summ = {}
    for fam in ("dn", "gdn"):
        fl = [R_all.get((fam, "facts", d), {}).get("verdict") for d in ("A", "B")]
        tl = [R_all.get((fam, "topic", d), {}).get("verdict") for d in ("A", "B")]
        fam_facts = common(*fl) if all(fl) else "INCOMPLETE"
        fam_topic = common(*tl) if all(tl) else "INCOMPLETE"
        summ[fam] = {"facts": fam_facts, "facts_by_draw": fl, "topic": fam_topic, "topic_by_draw": tl}
        # pooled R
        tags = LAD[fam]
        if all((fam, "facts", d) in R_all for d in ("A", "B")):
            pooled = {t: np.concatenate([R_all[(fam, "F_stats")][d][t]["C_hid"] for d in ("A", "B")]) for t in tags}
            n = len(pooled[tags[0]]); idx = boot_idx(n, seed=BSEED + 2)
            Rp = {NSOFT[t]: float(pooled[t].mean() / pooled[tags[0]].mean()) for t in tags[1:]}
            Rci = {NSOFT[t]: ci(pooled[t][idx].mean(1) / pooled[tags[0]][idx].mean(1)) for t in tags[1:]}
            summ[fam]["R_pooled"] = {k: round(v, 4) for k, v in Rp.items()}; summ[fam]["R_pooled_ci"] = Rci
            summ[fam]["monotone"] = bool(Rp[1] > Rp[2] > Rp[4] > Rp[8])
            summ[fam]["_pooled_arrays"] = {NSOFT[t]: pooled[t] for t in tags}
        # placement family label
        pl = {}
        for t in tags[1:]:
            labs = [R_all.get((fam, "facts", d), {}).get("placement", {}).get(t, {}).get("label") for d in ("A", "B")]
            if all(labs):
                pl[t] = common(*labs)
        summ[fam]["placement_models"] = pl
        if len(pl) >= 3:
            vals = list(pl.values())
            summ[fam]["placement_family"] = "SENSITIVE" if sum(v == "PLACEMENT-SENSITIVE" for v in vals) >= 2 else ("COUNT-LIKE" if sum(v == "POSITION-INSENSITIVE" for v in vals) >= 2 else "MIXED")
        # Q3
        if fam_topic.startswith("STAYS") and fam_facts == "GRADUAL":
            q3 = "KEYLESS STAYS"
        elif fam_topic.startswith("FALLS") and fam_facts in ("GRADUAL", "STEP"):
            q3 = "TAKEOVER IS CONTENT-GENERAL"
        else:
            q3 = "INCONCLUSIVE"
        summ[fam]["Q3"] = q3
        t0 = [R_all.get((fam, "topic0", d), {}).get("verdict") for d in ("A", "B")]
        fam_t0 = common(*t0) if all(t0) else "INCOMPLETE"
        if fam_t0.startswith("STAYS") and fam_facts == "GRADUAL":
            q30 = "KEYLESS STAYS"
        elif fam_t0.startswith("FALLS") and fam_facts in ("GRADUAL", "STEP"):
            q30 = "TAKEOVER IS CONTENT-GENERAL"
        else:
            q30 = "INCONCLUSIVE"
        summ[fam]["topic_gap0"] = fam_t0; summ[fam]["topic_gap0_by_draw"] = t0; summ[fam]["Q3_gap0_addendum"] = q30
        f0 = [R_all.get((fam, "facts0", d), {}).get("verdict") for d in ("A", "B")]
        summ[fam]["facts_gap0_descriptive"] = common(*f0) if all(f0) else "INCOMPLETE"; summ[fam]["facts_gap0_by_draw"] = f0
        summ[fam]["Q3_decided_by"] = "registered (primary gaps)" if not fam_topic.startswith("NOT-TESTABLE") else "Addendum A1 (gap 0), because the registered primary topic label is NOT-TESTABLE"
    dn = summ["dn"]
    if dn["facts"] == "GRADUAL" and dn.get("monotone"):
        q1 = "P4 GENERALISES"
    elif dn["facts"] == "STEP":
        q1 = "STEP-IN-DELTANET"
    elif dn["facts"] == "NO-EVICTION":
        q1 = "NO-DECLINE"
    elif dn["facts"] == "NOT-TESTABLE":
        q1 = "UNTESTABLE"
    else:
        q1 = "MIXED / DRAW-DEPENDENT / INCOMPLETE (" + str(dn["facts"]) + ")"
    gd = summ["gdn"]
    if "R_pooled" in gd:
        rep = bool(gd["facts"] == "GRADUAL" and all(abs(gd["R_pooled"][r] - ZJ3_POOLED[r]) <= 0.10 for r in (1, 2, 4, 8)))
        gd["reproduces_ZJ3"] = rep
    if "R_pooled" in dn and "R_pooled" in gd:
        # family comparison with independent resamples
        pa, pb = dn["_pooled_arrays"], gd["_pooled_arrays"]
        ia, ib = boot_idx(len(pa[0]), seed=BSEED + 3), boot_idx(len(pb[0]), seed=BSEED + 4)
        cmp_ = {}
        for r in (1, 2, 4, 8):
            ba = pa[r][ia].mean(1) / pa[0][ia].mean(1); bb = pb[r][ib].mean(1) / pb[0][ib].mean(1)
            cmp_[r] = {"dR": round(dn["R_pooled"][r] - gd["R_pooled"][r], 4), "ci": ci(ba - bb)}
        summ["family_compare"] = {"dR": cmp_, "SAME_CURVE": bool(all(abs(v["dR"]) < 0.15 for v in cmp_.values()))}
    for fam in summ:
        if isinstance(summ[fam], dict):
            summ[fam].pop("_pooled_arrays", None)
    summ["Q1"] = q1
    p(json.dumps(summ, indent=1, default=str))
    json.dump({"summary": summ, "detail": {f"{k[0]}|{k[1]}|{k[2]}": v for k, v in R_all.items() if len(k) == 3}}, open(OUT / "an_scored.json", "w"), indent=1, default=str)
    open(OUT / "an_scored.txt", "w").write("\n".join(L) + "\n")


# ====================================================================================================================== readout 2
def ea():
    rows_out = {}
    for fam in ("dn", "gdn"):
        for t in LAD[fam]:
            if NSOFT[t] == 0 and False:
                continue
            for d in ("A", "B"):
                f = OUT / f"ea_{t}_{d}.json"
                if not f.exists():
                    continue
                meta = json.load(open(f)); z = np.load(OUT / f"ea_{t}_{d}.npz")
                Wf, Wc, Sf, Sc, Wall = z["Wf"], z["Wc"], z["Sf"], z["Sc"], z["Wall"]          # [items, arms, layers, heads]
                n = Wf.shape[0]; idx = boot_idx(n, seed=BSEED + 5)
                for ai, arm in enumerate(meta["arms"]):
                    enr = lambda ii: float(Wf[ii, ai].sum() / max(Wc[ii, ai].sum(), 1e-12))     # noqa: E731
                    en_i = np.array([enr(np.array([i])) for i in range(n)])
                    enr_all = float(Wf[:, ai].sum() / Wc[:, ai].sum())
                    bs = [float(Wf[ii, ai].sum() / Wc[ii, ai].sum()) for ii in idx[:500]]
                    surv = float(Sf[:, ai].mean()); alive = float((Sf[:, ai] >= 0.1).mean())
                    share = float(Wf[:, ai].sum() / Wall[:, ai].sum())
                    rows_out[f"{t}|{d}|{arm}"] = {"enrichment": round(enr_all, 3), "enrichment_ci": ci(np.array(bs)), "survival": round(surv, 4), "alive_share": round(alive, 3), "fact_share": round(share, 4),
                                                 "identity_err": meta["identity_max_rel_err_first_item"], "n_items": n}
    p("model|draw|arm: enrichment [CI], survival, alive share, fact share")
    for k, v in rows_out.items():
        p(k, v)
    for t in sum(LAD.values(), []):
        for d in ("A", "B"):
            a_, b_ = rows_out.get(f"{t}|{d}|vis"), rows_out.get(f"{t}|{d}|hid")
            if a_ and b_:
                p(f"{t} {d}: hidden/visible enrichment {b_['enrichment']/a_['enrichment']:.3f}  survival hidden/visible {b_['survival']/a_['survival']:.3f}")
    json.dump(rows_out, open(OUT / "an_ea.json", "w"), indent=1)
    open(OUT / "an_ea.txt", "w").write("\n".join(L) + "\n")


# ====================================================================================================================== POST HOC placement floor diagnostic
def placement_floor():
    """POST HOC (written after the draw-A outputs existed; labelled in the doc, Addendum A2).  For every hybrid and draw: per blind set B (the all-blind `hid` and the placement subsets) the identity
    margin m(B_id), its headroom H_B = m(B_id) - m(all-blind id), the registered C_B and C_B / H_B; and across all (model, set) points of a family and draw the Spearman and Pearson
    correlation of C_B with H_B.  Purpose: whether the registered placement contrast is explained by how much room above the memory-answer floor each set leaves."""
    def pearsonr(a, b):
        return (float(np.corrcoef(a, b)[0, 1]),)

    def spearmanr(a, b):
        ra = np.argsort(np.argsort(a)).astype(float); rb = np.argsort(np.argsort(b)).astype(float)
        return (float(np.corrcoef(ra, rb)[0, 1]),)
    out = {}
    for fam in ("dn", "gdn"):
        for d in ("A", "B"):
            pts = []
            for t in LAD[fam][1:]:
                x = load("facts", t, d)
                if x is None:
                    continue
                M = fact_m(x); gaps = x["meta"]["gaps"]; PG = [i for i, g in enumerate(gaps) if g != 0]
                mb = M["hid_id"][:, PG].mean()
                sets = ["hid"] + sorted({c[:-3] for c in x["meta"]["conds"] if c.startswith("hb_") and c.endswith("_id")})
                for sname in sets:
                    mid = M[f"{sname}_id"][:, PG].mean(); C = (M[f"{sname}_rswm"] - M[f"{sname}_sw"])[:, PG].mean()
                    H = float(mid - mb)
                    pts.append((t, sname, float(mid), H, float(C)))
                    p(f"{fam} {d} {t} {sname}: m(id) {mid:+.2f}  headroom {H:+.2f}  C {C:.2f}  C/headroom {C / H if H > 1.0 else float('nan'):.2f}")
            if len(pts) >= 6:
                Hs, Cs = np.array([q[3] for q in pts]), np.array([q[4] for q in pts])
                sp, pe = spearmanr(Hs, Cs)[0], pearsonr(Hs, Cs)[0]
                p(f"  {fam} {d}: across {len(pts)} (model, set) points: Spearman(C, headroom) {sp:+.2f}  Pearson {pe:+.2f}")
                out[f"{fam}|{d}"] = {"spearman": float(sp), "pearson": float(pe), "n": len(pts), "points": pts}
    json.dump(out, open(OUT / "an_placement_floor_posthoc.json", "w"), indent=1)
    open(OUT / "an_placement_floor_posthoc.txt", "w").write("\n".join(L) + "\n")


def topic_desc():
    """POST HOC descriptive (Addendum A2): R_T at the registered primary gaps (128 / 512 / 1,024) and R_T - R_F at the primary gaps for every (family, draw), computed whether or not the
    registered pure-model testability line (visible accuracy >= 0.6) is met, plus pooled over draws.  Nothing here changes a registered label."""
    for fam in ("dn", "gdn"):
        tags = LAD[fam]
        TT, FF = {}, {}
        for d in ("A", "B"):
            TT[d] = {t: stats_topic(load("topic", t, d)) for t in tags}
            FF[d] = {t: stats_facts(load("facts", t, d)) for t in tags}
        for d in ("A", "B", "pooled"):
            if d == "pooled":
                T = {t: {k: np.concatenate([TT[x][t][k] for x in "AB"]) for k in ("C_T", "C_T_gap0", "acc_vis")} for t in tags}
                Fx = {t: {k: np.concatenate([FF[x][t][k] for x in "AB"]) for k in ("C_hid", "C_hid_g0")} for t in tags}
            else:
                T, Fx = TT[d], FF[d]
            nT, nF = len(T[tags[0]]["C_T"]), len(Fx[tags[0]]["C_hid"])
            iT, iF = boot_idx(nT, seed=BSEED + 7), boot_idx(nF, seed=BSEED + 8)
            p(f"{fam} {d}: pure visible accuracy at primary gaps {T[tags[0]]['acc_vis'].mean():.2f}")
            for t in tags[1:]:
                bT = T[t]["C_T"][iT].mean(1) / T[tags[0]]["C_T"][iT].mean(1); bF = Fx[t]["C_hid"][iF].mean(1) / Fx[tags[0]]["C_hid"][iF].mean(1)
                RT = T[t]["C_T"].mean() / T[tags[0]]["C_T"].mean(); RF = Fx[t]["C_hid"].mean() / Fx[tags[0]]["C_hid"].mean()
                b0 = T[t]["C_T_gap0"][iT].mean(1) / T[tags[0]]["C_T_gap0"][iT].mean(1)
                R0 = T[t]["C_T_gap0"].mean() / T[tags[0]]["C_T_gap0"].mean()
                p(f"   {t}: R_T(primary gaps) {RT:.3f} {ci(bT)}  R_F {RF:.3f}  R_T - R_F {RT - RF:+.3f} {ci(bT - bF)}   |  R_T(gap 0) {R0:.3f} {ci(b0)}")
    open(OUT / "an_topic_primary_desc_posthoc.txt", "w").write("\n".join(L) + "\n")


if __name__ == "__main__":
    {"known": known, "screen": screen, "scored": scored, "ea": ea, "placement_floor": placement_floor, "topic_desc": topic_desc}[sys.argv[1]]()
