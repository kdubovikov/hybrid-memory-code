"""Analysis of the masked state swap in the GLA, HGRN2 and RetNet ladders (Section 4, Figure 2): `scored` computes R(n), `ea` the key survival and read share of `tab:storage`.

pub39 ZL3 analysis (registered in [record ZL3, not released]).  Subcommands:
  known FAM   : intersection of the five screen prior-known lists -> known_<fam>.json (+ counts per split).
  screen FAM  : print the screen summary and the go criteria S-a ... S-e.
  decide FAM  : apply the registered screen rules -> decision_<fam>.json (facts gaps, topic gap, testability).
  scored      : the registered scored analysis (facts, keyless topic with the graded readout, matched-gap contrast, verdicts) for every family with data; writes an_scored.{json,txt}.
  ea          : readout 2 (descriptive) -> an_ea.{json,txt}.
Seeds: bootstrap 39399 (2,000 resamples; five seeds 39399-39403 for the label-robustness check)."""
from hybridmem import paths
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import masked_swap_diagonal as L  # noqa: E402
OUT = paths.RESULTS / "masked_state_swap_diagonal"
LAD, NSOFT = L.LADDERS, L.NSOFT
BOOT, BSEED = 2000, 39399
TH_EVICT, TH_KEEP = 0.25, 0.50
GATE_F = 1.0            # logits, facts
GATE_P = 0.15           # probability points, topic
ACC_LINE = 0.6          # visible own-passage accuracy testability line
UNSAT_MAX = 0.9         # unsaturated iff the pure model's visible accuracy is in [0.6, 0.9]
S_KNOWN_MIN = 30        # S-a5: the model knows >= 30 of the 167 pool facts with no context (weights / tokenizer sanity)
S_ITEMS_MIN = 16
LINE_F512, LINE_F128 = 1.0, 1.0
TOPICS = L.TD3.TOPICS
LINES = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s); LINES.append(s)


def ci(x, q=(2.5, 97.5)):
    return [round(float(np.percentile(x, q[0])), 4), round(float(np.percentile(x, q[1])), 4)]


def boot_idx(n, seed=BSEED, B=BOOT):
    return np.random.default_rng(seed).integers(0, n, size=(B, n))


def load(kind, tag, draw):
    f = OUT / f"{kind}_{tag}_{draw}.json"
    if not f.exists():
        return None
    return dict(meta=json.load(open(f)), **{k: v for k, v in np.load(OUT / f"{kind}_{tag}_{draw}.npz").items()})


def pairs_mean(a):
    return a.reshape(a.shape[0] // 2, 2, *a.shape[1:]).mean(1)


# ====================================================================================================================== known / screen / decide
def known(fam):
    from hybridmem import softmax_ladder as J
    sets = {}
    for t in LAD[fam]:
        f = OUT / f"screen_{t}.json"
        if f.exists():
            sets[t] = {tuple(x) for x in json.load(open(f))["known"]}
    allk = set.intersection(*sets.values())
    F = J.pool_facts(); SP = J.split_pool(F)
    cnt = {k: sum((f[0], f[1]) in allk for f in SP[k]) for k in SP}
    json.dump({"tags": sorted(sets), "all_known": sorted(allk), "n_known": {t: len(v) for t, v in sets.items()}, "counts_by_split": cnt}, open(OUT / f"known_{fam}.json", "w"), indent=1)
    print(fam, "n known", {t: len(v) for t, v in sets.items()}, "| intersection", len(allk), "| by split", cnt)
    return cnt


def screen_numbers(fam):
    """per model: plumbing maxima, known count, facts C by gap (screen), pilot accuracy by gap, topic swap smoke test."""
    res = {}
    for t in LAD[fam]:
        f = OUT / f"screen_{t}.json"
        if not f.exists():
            res[t] = None; continue
        s = json.load(open(f)); z = np.load(OUT / f"screen_{t}.npz")
        cn = s["fact_conds"]; LG = z["LG"]; gF = s["fact_gaps"]
        mm = LG[..., 0] - LG[..., 1]                                      # [items, gaps, conds]
        r = {"softmax": s["softmax_layers"], "n_linear": s["n_linear"], "types": s["linear_types"], "known": len(s["known"]), "unmatched": s["load_report"]["unmatched"]}
        r["C_by_gap"] = {g: round(float((mm[:, gi, cn.index("hid_rswm")] - mm[:, gi, cn.index("hid_sw")]).mean()), 3) for gi, g in enumerate(gF)}
        r["E_vis_by_gap"] = {g: round(float((mm[:, gi, cn.index("vis_id")] - mm[:, gi, cn.index("vis_sw")]).mean()), 3) for gi, g in enumerate(gF)}
        ch = s["checks"]["fact_items"]
        r["chk_f"] = {k: max(c.get(k, 0.0) for c in ch) for k in ("plain_vs_seg", "lam1", "empty_hide", "hid_vs_vis", "pure_swap_vs_donor")}
        ct = s["checks"]["topic_items"]
        r["chk_t"] = {k: max(c.get(k, 0.0) for c in ct) for k in ("plain_vs_seg", "lam1", "empty_hide", "hid_vs_vis", "pure_swap_vs_donor")}
        PL = z["PL"]; rows = s["pilot_rows"]; hi = np.array([q["topic_idx"] for q in rows])
        r["pilot_acc"] = {g: round(float((PL[:, gi].argmax(1) == hi).mean()), 3) for gi, g in enumerate(s["pilot_gaps"])}
        r["pilot_n"] = len(rows)
        # topic swap smoke
        cnT = s["topic_conds"]; TL = z["TLG"]; trows = s["topic_rows"]; gT = s["topic_gaps"]
        thi = np.array([q["host_idx"] for q in trows]); tdi = np.array([q["donor_idx"] for q in trows]); r_ = np.arange(len(trows))
        lp = TL - np.log(np.exp(TL).sum(-1, keepdims=True))
        sm = {}
        for gi, g in enumerate(gT):
            pdon = lambda c: np.exp(lp[r_, gi, cnT.index(c), :][r_, tdi])   # noqa: E731
            sm[g] = {"acc_vis": round(float((TL[r_, gi, cnT.index("vis_id"), :].argmax(1) == thi).mean()), 3), "P_sw_minus_rswm_hid": round(float((pdon("hid_sw") - pdon("hid_rswm")).mean()), 3),
                     "pdon_hid_sw": round(float(pdon("hid_sw").mean()), 3), "pdon_hid_id": round(float(pdon("hid_id").mean()), 3), "pdon_dist": round(float(pdon("hid_dist").mean()), 3)}
        r["topic_smoke"] = sm
        res[t] = r
    return res


def screen(fam):
    R = screen_numbers(fam)
    for t in LAD[fam]:
        r = R[t]
        if r is None:
            print(t, "MISSING"); continue
        print(f"{t}: softmax {r['softmax']} linear {r['n_linear']} {r['types']} unmatched {r['unmatched']} known {r['known']}  pilot acc {r['pilot_acc']} (n {r['pilot_n']})")
        print(f"   facts screen C(hid_rswm-hid_sw) by gap {r['C_by_gap']}  E_vis {r['E_vis_by_gap']}")
        print(f"   checks facts {r['chk_f']}  topic {r['chk_t']}")
        print(f"   topic swap smoke {r['topic_smoke']}")
    return R


def decide(fam):
    R = screen_numbers(fam)
    tags = LAD[fam]
    d = {"fam": fam, "known": f"results/masked_state_swap_diagonal/known_{fam}.json", "tags": tags}
    miss = [t for t in tags if R[t] is None]
    if miss:
        print("MISSING screens", miss); return None
    cnt = known(fam)
    # S-a plumbing
    sa = {}
    for t in tags:
        r = R[t]
        ok = r["chk_f"]["plain_vs_seg"] < 0.25 and r["chk_f"]["lam1"] < 0.05 and r["chk_f"]["empty_hide"] < 1e-5 and r["chk_t"]["plain_vs_seg"] < 0.25 and r["chk_t"]["lam1"] < 0.05 and r["chk_t"]["empty_hide"] < 1e-5
        if r["softmax"] == []:
            ok = ok and r["chk_f"]["hid_vs_vis"] < 1e-3 and r["chk_f"]["pure_swap_vs_donor"] < 0.05 and r["chk_t"]["hid_vs_vis"] < 1e-3 and r["chk_t"]["pure_swap_vs_donor"] < 0.05
        sa[t] = {"plumbing": bool(ok), "known_ok": bool(r["known"] >= S_KNOWN_MIN)}
    d["S_a"] = sa
    d["S_a_all"] = bool(all(v["plumbing"] and v["known_ok"] for v in sa.values()))
    # facts line (pure model)
    pure = R[tags[0]]
    C = pure["C_by_gap"]
    d["C_pure_screen"] = C
    d["S_c_items"] = {"A": cnt["A"], "B": cnt["B"], "ok": bool(cnt["A"] >= S_ITEMS_MIN and cnt["B"] >= S_ITEMS_MIN)}
    if C[512] >= LINE_F512:
        gf, rule = [128, 512, 1024], "C(512) >= 1.0: default gaps"
    elif C[128] >= LINE_F128:
        gf, rule = [32, 64, 128], "C(512) < 1.0, C(128) >= 1.0: short gaps"
    else:
        gf, rule = None, "C(512) < 1.0 and C(128) < 1.0: facts not testable"
    d["facts_line_passed"] = bool(gf is not None)
    d["facts_testable"] = True                 # advisory only: the facts arm always runs (docs 2: the screen line has never been seen to pass, so it cannot stop work)
    d["facts_rule"] = rule
    d["gaps_f_primary"] = gf if gf is not None else [128, 512, 1024]
    # topic gap
    acc = {t: R[t]["pilot_acc"] for t in tags}
    gt, ok = None, False
    for g in sorted(L.GAP_CAND_T, reverse=True):
        if all(acc[t][g] >= ACC_LINE for t in tags):
            gt, ok = g, True
            break
    if gt is None:
        gt = min(L.GAP_CAND_T)
    d["pilot_acc"] = acc
    d["gap_t"] = gt
    d["topic_pilot_pass"] = ok
    d["pilot_pure_in_band_at_gap_t"] = bool(0.6 <= acc[tags[0]][gt] <= UNSAT_MAX)
    d["gaps_t"] = sorted({gt, 128})
    d["gaps_f"] = sorted(set(d["gaps_f_primary"]) | {gt})
    json.dump(d, open(OUT / f"decision_{fam}.json", "w"), indent=1)
    print(json.dumps(d, indent=1))
    return d


# ====================================================================================================================== facts
def classify(R):
    return "EVICTED" if R < TH_EVICT else ("RETAINED" if R >= TH_KEEP else "PARTIAL")


def fact_verdict(Rpt, gate):
    """ZK4's rule."""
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


def takeover_label(Rpt, gate):
    """registered keyed-takeover label of a ladder in one draw: TAKEOVER iff R(4) < 0.5 and R(8) < 0.25; NO_TAKEOVER iff R(8) >= 0.5; else PARTIAL."""
    if not gate:
        return "NOT-TESTABLE"
    if Rpt[8] >= TH_KEEP:
        return "NO_TAKEOVER"
    if Rpt[4] < TH_KEEP and Rpt[8] < TH_EVICT:
        return "TAKEOVER"
    return "PARTIAL"


def fact_m(x):
    cn = x["meta"]["conds"]; LG = x["LG"]
    return {c: LG[:, :, k, 0] - LG[:, :, k, 1] for k, c in enumerate(cn)}          # [items, gaps]


def stats_facts(x):
    M = fact_m(x)
    gaps = x["meta"]["gaps"]; dec = x["meta"]["decision"]
    PG = [gaps.index(g) for g in dec["gaps_f_primary"]]
    gt = gaps.index(dec["gap_t"])
    g = lambda a: a[:, PG].mean(1)   # noqa: E731
    o = {"C_hid": g(M["hid_rswm"] - M["hid_sw"]), "C_hid_rsw": g(M["hid_rsw"] - M["hid_sw"]), "C_vis": g(M["vis_rswm"] - M["vis_sw"]), "C_vis_rsw": g(M["vis_rsw"] - M["vis_sw"]),
         "hide_cost": g(M["vis_id"] - M["hid_id"]), "pctx_vis": g((M["vis_id"] > 0).astype(float)), "pctx_hid": g((M["hid_id"] > 0).astype(float)), "pctx_dist_hid": g((M["hid_dist"] > 0).astype(float)),
         "C_hid_gt": (M["hid_rswm"] - M["hid_sw"])[:, gt], "C_hid_gt_rsw": (M["hid_rsw"] - M["hid_sw"])[:, gt]}
    for k_, gg in enumerate(gaps):
        o[f"C_hid_g{gg}"] = (M["hid_rswm"] - M["hid_sw"])[:, k_]
    return o


def ladder_facts(D, tags, idx, key="C_hid", rsw_key="C_hid_rsw", vis_key="C_vis"):
    res = {"models": {}}
    base = D[tags[0]][key]
    res["gate_pure"] = bool(base.mean() >= GATE_F and ci(base[idx].mean(1))[0] > 0)
    Rpt = {}
    for t in tags:
        st = D[t]
        r = {k: {"mean": round(float(v.mean()), 4), "ci": ci(v[idx].mean(1))} for k, v in st.items() if k in (key, rsw_key, vis_key, "hide_cost", "pctx_vis", "pctx_hid")}
        if t != tags[0]:
            R = float(st[key].mean() / base.mean())
            r["R_hid"] = {"mean": round(R, 4), "ci": ci(st[key][idx].mean(1) / base[idx].mean(1)), "class": classify(R)}
            r["R_vis"] = {"mean": round(float(st[vis_key].mean() / D[tags[0]][vis_key].mean()), 4)}
            r["R_hid_rsw"] = {"mean": round(float(st[rsw_key].mean() / D[tags[0]][rsw_key].mean()), 4)}
            Rpt[NSOFT[t]] = R
        res["models"][t] = r
    res["R"] = {k: round(v, 4) for k, v in Rpt.items()}
    res["verdict"] = fact_verdict(Rpt, res["gate_pure"]) if all(k in Rpt for k in (1, 2, 4, 8)) else "INCOMPLETE"
    res["takeover"] = takeover_label(Rpt, res["gate_pure"]) if all(k in Rpt for k in (1, 2, 4, 8)) else "INCOMPLETE"
    return res


# ====================================================================================================================== topic (graded readout)
def topic_stats(x):
    """for every scored gap: per pair arrays.  P_T = p_donor(hid_sw) - p_donor(hid_rswm) (probability scale, softmax over the ten class log-masses), C_T the log-margin analogue, acc_vis."""
    cn = x["meta"]["conds"]; LG = x["LG"].astype(np.float64); rows = x["meta"]["rows"]; gaps = x["meta"]["gaps"]
    hi = np.array([r["host_idx"] for r in rows]); di = np.array([r["donor_idx"] for r in rows]); r_ = np.arange(len(rows))
    lp = LG - np.log(np.exp(LG - LG.max(-1, keepdims=True)).sum(-1, keepdims=True)) - LG.max(-1, keepdims=True)
    out = {}
    for gi, g in enumerate(gaps):
        pdon = {c: np.exp(lp[r_, gi, k, :][r_, di]) for k, c in enumerate(cn)}
        mT = {c: LG[r_, gi, k, :][r_, di] - LG[r_, gi, k, :][r_, hi] for k, c in enumerate(cn)}
        acc = np.array([float(LG[j, gi, cn.index("vis_id"), :].argmax() == hi[j]) for j in r_])
        top = lambda c: np.array([float(LG[j, gi, cn.index(c), :].argmax() == di[j]) for j in r_])   # noqa: E731
        o = {"P_T": pairs_mean(pdon["hid_sw"] - pdon["hid_rswm"]), "P_T_rsw": pairs_mean(pdon["hid_sw"] - pdon["hid_rsw"]), "C_T": pairs_mean(mT["hid_sw"] - mT["hid_rswm"]),
             "C_T_rsw": pairs_mean(mT["hid_sw"] - mT["hid_rsw"]), "P_T_vis": pairs_mean(pdon["vis_sw"] - pdon["vis_rswm"]), "acc_vis": pairs_mean(acc),
             "pdon_hid_sw": pairs_mean(pdon["hid_sw"]), "pdon_hid_rswm": pairs_mean(pdon["hid_rswm"]), "pdon_hid_dist": pairs_mean(pdon["hid_dist"]), "pdon_hid_id": pairs_mean(pdon["hid_id"]),
             "top_hid_sw": pairs_mean(top("hid_sw")), "top_hid_dist": pairs_mean(top("hid_dist"))}
        out[g] = o
    return out


def ladder_topic(D, tags, idx, key="P_T"):
    res = {"models": {}}
    base = D[tags[0]]
    pure_acc = float(base["acc_vis"].mean())
    gate_line = GATE_P if key == "P_T" else 1.0
    gate = bool(pure_acc >= ACC_LINE and base[key].mean() >= gate_line and ci(base[key][idx].mean(1))[0] > 0)
    res["gate_pure"] = gate; res["pure_acc"] = round(pure_acc, 3)
    res["saturation"] = "UNSATURATED" if (ACC_LINE <= pure_acc <= UNSAT_MAX) else ("NEAR-CEILING" if pure_acc > UNSAT_MAX else "UNTESTABLE-ACC")
    rungs = []
    for t in tags:
        st = D[t]
        r = {k: {"mean": round(float(v.mean()), 4), "ci": ci(v[idx].mean(1))} for k, v in st.items()}
        if t != tags[0]:
            R = float(st[key].mean() / base[key].mean())
            testable = bool(st["acc_vis"].mean() >= ACC_LINE)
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
    return res


def common(a, b):
    return a if a == b else "DRAW-DEPENDENT"


def scored():
    A = {}
    SUMM = {}
    for fam in LAD:
        tags = LAD[fam]
        F, T = {}, {}
        for d in ("A", "B"):
            fx = {t: load("facts", t, d) for t in tags}
            tx = {t: load("topic", t, d) for t in tags}
            F[d] = {t: stats_facts(v) for t, v in fx.items() if v is not None}
            T[d] = {t: topic_stats(v) for t, v in tx.items() if v is not None}
            dec = next((v["meta"]["decision"] for v in list(fx.values()) + list(tx.values()) if v is not None), None)
            if dec is None:
                continue
            gt = dec["gap_t"]
            if all(t in F[d] for t in tags):
                n = len(F[d][tags[0]]["C_hid"]); idx = boot_idx(n)
                res = ladder_facts(F[d], tags, idx)
                Dgt = {t: {"C_hid": st["C_hid_gt"], "C_hid_rsw": st["C_hid_gt_rsw"], "C_vis": st["C_vis"], "hide_cost": st["hide_cost"], "pctx_vis": st["pctx_vis"], "pctx_hid": st["pctx_hid"]} for t, st in F[d].items()}
                res["at_gap_t"] = ladder_facts(Dgt, tags, idx)
                A[(fam, "facts", d)] = res
                p(f"\n=== {fam} FACTS draw {d}: n_items {n} primary gaps {dec['gaps_f_primary']}  gate {res['gate_pure']}  verdict {res['verdict']}  takeover {res['takeover']}  R {res['R']}")
                for t in tags:
                    m_ = res["models"][t]
                    p(f"  {t}: C_hid {m_['C_hid']['mean']:.2f} {m_['C_hid']['ci']}  C_hid_rsw {m_['C_hid_rsw']['mean']:.2f}  C_vis {m_['C_vis']['mean']:.2f}  hide {m_['hide_cost']['mean']:.2f}  Pctx vis {m_['pctx_vis']['mean']:.2f} hid {m_['pctx_hid']['mean']:.2f}"
                      + (f"  R_hid {m_['R_hid']['mean']:.3f} {m_['R_hid']['ci']} {m_['R_hid']['class']}  R_vis {m_['R_vis']['mean']:.3f}  R_hid_rsw {m_['R_hid_rsw']['mean']:.3f}" if "R_hid" in m_ else ""))
                p(f"  [matched gap {gt}] R_F {res['at_gap_t']['R']}  (gate at that gap {res['at_gap_t']['gate_pure']})")
            if all(t in T[d] for t in tags):
                n = len(T[d][tags[0]][gt]["P_T"]); idx = boot_idx(n, seed=BSEED + 1)
                for gg in dec["gaps_t"]:
                    key_ = "primary" if gg == gt else "gap128"
                    res = ladder_topic({t: T[d][t][gg] for t in tags}, tags, idx)
                    resC = ladder_topic({t: T[d][t][gg] for t in tags}, tags, idx, key="C_T")
                    res["log_margin_version"] = {"verdict": resC["verdict"], "gate_pure": resC["gate_pure"], "R_T": {t: resC["models"][t]["R_T"]["mean"] for t in tags[1:]}}
                    if gg == gt and (fam, "facts", d) in A:
                        rf = A[(fam, "facts", d)]["at_gap_t"]
                        nF = len(F[d][tags[0]]["C_hid"]); iF = boot_idx(nF, seed=BSEED + 6)
                        cm = {}
                        for t in tags[1:]:
                            bT = T[d][t][gg]["P_T"][idx].mean(1) / T[d][tags[0]][gg]["P_T"][idx].mean(1)
                            bF = F[d][t]["C_hid_gt"][iF].mean(1) / F[d][tags[0]]["C_hid_gt"][iF].mean(1)
                            cm[t] = {"R_T_minus_R_F": round(res["models"][t]["R_T"]["mean"] - rf["models"][t]["R_hid"]["mean"], 4), "ci": ci(bT - bF)}
                        res["matched_R_T_minus_R_F"] = cm
                    A[(fam, "topic" if gg == gt else "topic128", d)] = res
                    p(f"\n=== {fam} TOPIC draw {d} gap {gg} ({key_}): n_pairs {n}  gate {res['gate_pure']} pure acc {res['pure_acc']} {res['saturation']}  verdict {res['verdict']}  testable rungs {res['testable_rungs']}  [log-margin version: {res['log_margin_version']['verdict']}]")
                    for t in tags:
                        m_ = res["models"][t]
                        p(f"  {t}: acc_vis {m_['acc_vis']['mean']:.2f}  P_T {m_['P_T']['mean']:.3f} {m_['P_T']['ci']}  P_T_rsw {m_['P_T_rsw']['mean']:.3f}  C_T {m_['C_T']['mean']:.2f}  pdon hid_sw {m_['pdon_hid_sw']['mean']:.2f} rswm {m_['pdon_hid_rswm']['mean']:.2f} dist {m_['pdon_hid_dist']['mean']:.2f} id {m_['pdon_hid_id']['mean']:.2f}"
                          + (f"  R_T {m_['R_T']['mean']:.3f} {m_['R_T']['ci']} testable {m_['R_T']['testable']}" if "R_T" in m_ else ""))
                    if "matched_R_T_minus_R_F" in res:
                        p("  matched-gap R_T - R_F", res["matched_R_T_minus_R_F"])
        SUMM[fam] = {"F": F, "T": T}
    # ---------------- family verdicts
    p("\n=== VERDICTS")
    out = {}
    for fam in LAD:
        tags = LAD[fam]
        fl = [A.get((fam, "facts", d), {}).get("verdict") for d in ("A", "B")]
        tk = [A.get((fam, "facts", d), {}).get("takeover") for d in ("A", "B")]
        tl = [A.get((fam, "topic", d), {}).get("verdict") for d in ("A", "B")]
        sat = [A.get((fam, "topic", d), {}).get("saturation") for d in ("A", "B")]
        if not any(fl) and not any(tl):
            continue
        o = {"facts_by_draw": fl, "takeover_by_draw": tk, "topic_by_draw": tl, "saturation_by_draw": sat}
        o["facts"] = common(*fl) if all(fl) else "INCOMPLETE"
        o["takeover"] = common(*tk) if all(tk) else "INCOMPLETE"
        o["topic"] = common(*tl) if all(tl) else "INCOMPLETE"
        if all((fam, "facts", d) in A for d in ("A", "B")):
            F = SUMM[fam]["F"]
            pooled = {t: np.concatenate([F[d][t]["C_hid"] for d in ("A", "B")]) for t in tags}
            n = len(pooled[tags[0]]); idx = boot_idx(n, seed=BSEED + 2)
            Rp = {NSOFT[t]: float(pooled[t].mean() / pooled[tags[0]].mean()) for t in tags[1:]}
            o["R_pooled"] = {k: round(v, 4) for k, v in Rp.items()}
            o["R_pooled_ci"] = {NSOFT[t]: ci(pooled[t][idx].mean(1) / pooled[tags[0]][idx].mean(1)) for t in tags[1:]}
            o["monotone"] = bool(Rp[1] > Rp[2] > Rp[4] > Rp[8])
            pg = {t: np.concatenate([F[d][t]["C_hid_gt"] for d in ("A", "B")]) for t in tags}
            o["R_F_at_gap_t_pooled"] = {NSOFT[t]: round(float(pg[t].mean() / pg[tags[0]].mean()), 4) for t in tags[1:]}
        if all((fam, "topic", d) in A for d in ("A", "B")):
            T = SUMM[fam]["T"]
            gt = next(v["meta"]["decision"]["gap_t"] for v in [load("topic", tags[0], "A")])
            pooled = {t: np.concatenate([T[d][t][gt]["P_T"] for d in ("A", "B")]) for t in tags}
            n = len(pooled[tags[0]]); idx = boot_idx(n, seed=BSEED + 3)
            o["R_T_pooled"] = {NSOFT[t]: round(float(pooled[t].mean() / pooled[tags[0]].mean()), 4) for t in tags[1:]}
            o["R_T_pooled_ci"] = {NSOFT[t]: ci(pooled[t][idx].mean(1) / pooled[tags[0]][idx].mean(1)) for t in tags[1:]}
        # Q3 content-type verdict
        sat_ok = all(s == "UNSATURATED" for s in sat) if all(sat) else False
        if o["takeover"] == "TAKEOVER" and o["topic"] == "STAYS":
            o["q3"] = "KEYLESS STAYS" if sat_ok else "STAYS-NEAR-CEILING (not informative about the keyless split)"
        elif o["takeover"] == "TAKEOVER" and o["topic"] == "FALLS":
            o["q3"] = "TAKEOVER IS CONTENT-GENERAL"
        else:
            o["q3"] = "INCONCLUSIVE"
        out[fam] = o
        p(f"{fam}: facts {o['facts']} {fl}; keyed takeover {o['takeover']} {tk}; topic {o['topic']} {tl} saturation {sat}; Q3 {o['q3']}")
        if "R_pooled" in o:
            p(f"    pooled R {o['R_pooled']} {o['R_pooled_ci']} monotone {o['monotone']}; R_F at gap_t {o['R_F_at_gap_t_pooled']}")
        if "R_T_pooled" in o:
            p(f"    pooled R_T {o['R_T_pooled']} {o['R_T_pooled_ci']}")
    tk_all = [o["takeover"] for o in out.values()]
    if tk_all and all(t in ("TAKEOVER", "NOT-TESTABLE") for t in tk_all) and sum(t == "TAKEOVER" for t in tk_all) >= 2:
        verdict = "KEYED_TAKEOVER_GENERAL"
    elif any(t == "NO_TAKEOVER" for t in tk_all):
        verdict = "KEYED_TAKEOVER_NOT_GENERAL"
    else:
        verdict = "KEYED_TAKEOVER_MIXED"
    p(f"\nCross-family (keyed): {verdict}  ({dict(zip(out, tk_all))})")
    json.dump({"families": out, "cross_family_keyed": verdict}, open(OUT / "an_scored.json", "w"), indent=1, default=str)
    (OUT / "an_scored.txt").write_text("\n".join(LINES))
    # full per-model arrays are in the facts_/topic_ files; the analysis summary above is the registered output


def robustness():
    """registered check (section 3): the CI-dependent gates (facts: C(pure) >= 1.0 logit with CI lower > 0; topic: P_T(pure) >= 0.15 with CI lower > 0 and visible accuracy >= 0.6) recomputed under
    bootstrap seeds 39399-39403 for every family, draw and topic gap.  Prints the gate per seed and the smallest CI lower bound; any flip is reported.  (Code written after the scored outputs existed;
    it implements the check as registered.)"""
    out = {}
    for fam, tags in LAD.items():
        for d in ("A", "B"):
            fx = load("facts", tags[0], d); tx = load("topic", tags[0], d)
            if fx is None or tx is None:
                continue
            st = stats_facts(fx); base = st["C_hid"]; n = len(base)
            gates = []
            lows = []
            for sd in range(BSEED, BSEED + 5):
                lo = ci(base[boot_idx(n, seed=sd)].mean(1))[0]
                lows.append(lo); gates.append(bool(base.mean() >= GATE_F and lo > 0))
            out[f"{fam}|{d}|facts"] = {"gates": gates, "min_ci_lower": round(min(lows), 3), "flip": len(set(gates)) > 1}
            ts = topic_stats(tx)
            for g, o in ts.items():
                n = len(o["P_T"]); gates = []; lows = []
                for sd in range(BSEED, BSEED + 5):
                    lo = ci(o["P_T"][boot_idx(n, seed=sd)].mean(1))[0]
                    lows.append(lo); gates.append(bool(o["acc_vis"].mean() >= ACC_LINE and o["P_T"].mean() >= GATE_P and lo > 0))
                out[f"{fam}|{d}|topic@{g}"] = {"gates": gates, "min_ci_lower": round(min(lows), 3), "flip": len(set(gates)) > 1, "pure_acc": round(float(o["acc_vis"].mean()), 3)}
    for k, v in out.items():
        p(k, v)
    p("flips:", [k for k, v in out.items() if v["flip"]])
    json.dump(out, open(OUT / "an_robustness.json", "w"), indent=1)
    (OUT / "an_robustness.txt").write_text("\n".join(LINES))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "known":
        known(sys.argv[2])
    elif cmd == "screen":
        screen(sys.argv[2])
    elif cmd == "decide":
        decide(sys.argv[2])
    elif cmd == "scored":
        scored()
    elif cmd == "robust":
        robustness()
    elif cmd == "ea":
        from experiments.ladders.masked_state_swap_diagonal import run_effective_attention as EA
        EA.analyse()
    else:
        raise SystemExit(f"unknown command {cmd}")
