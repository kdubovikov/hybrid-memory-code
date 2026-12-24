"""Analysis of the first masked state swap run (Gated DeltaNet only); the paper uses it as an earlier replication, not for its numbers.

pub37 ZJ3 analysis.  Subcommands:
  known   : merge the screen jobs' prior-known lists into results/masked_state_swap_pilot/known_all.json (intersection over all six models) and print per-draw counts.
  screen  : print the unscored screen summary and the go-criteria checks S1-a..S1-d.
  scored  : the registered analysis ([record ZJ3, not released] section 2): per draw A / B and pooled, writes an_scored.json and an_scored.txt.
            Optional second argument: a directory with the facts_/lang_ files (default results/masked_state_swap_pilot).  Third: a tag list.
"""
from hybridmem import paths
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = paths.RESULTS / "masked_state_swap_pilot"
TAGS = ["g13", "h241", "h121", "h61", "h31", "tf13"]


def load_screen():
    return {t: json.load(open(OUT / f"screen_{t}.json")) | {"npz": dict(np.load(OUT / f"screen_{t}.npz"))} for t in TAGS if (OUT / f"screen_{t}.json").exists()}


def known():
    from hybridmem import softmax_ladder as J
    S = load_screen()
    sets = {t: {tuple(x) for x in S[t]["known"]} for t in S}
    allk = set.intersection(*sets.values())
    F = J.pool_facts(); SP = J.split_pool(F)
    cnt = {k: sum((f[0], f[1]) in allk for f in SP[k]) for k in SP}
    json.dump({"tags": sorted(S), "all_known": sorted(allk), "n_known": {t: len(v) for t, v in sets.items()}, "counts_by_split": cnt}, open(OUT / "known_all.json", "w"), indent=1)
    print("n known per model", {t: len(v) for t, v in sets.items()}, "| intersection", len(allk), "| by split", cnt)


def screen():
    S = load_screen()
    for t, s in S.items():
        cn = s["conds"]; LG = s["npz"]["LG"]            # [items, gaps=1, conds, 5]
        m = LG[:, 0, :, 0] - LG[:, 0, :, 1]
        row = {c: round(float(m[:, cn.index(c)].mean()), 2) for c in cn}
        print(f"{t}: softmax {s['softmax_layers']} lin {s['n_linear']} conv {s['conv_backend']} known {len(s['known'])} items {m.shape[0]}  mean margin cf-true {row}")
        if "vis_sw" in cn:
            print(f"    E_vis = m(vis_id)-m(vis_sw) {row['vis_id']-row['vis_sw']:+.2f}   E_hid = m(hid_id)-m(hid_sw) {row['hid_id']-row['hid_sw']:+.2f}   hid-vs-vis identity gap {row['vis_id']-row['hid_id']:+.2f}")
        chks = s["checks"]["items"]
        print("    checks:", {k: max(c.get(k, 0.0) for c in chks) for k in ("plain_vs_seg", "lam1", "hid_vs_vis", "empty_hide")}, "attend" if False else "")
        rows = s["lang_rows"]
        for c in ("vis_id", "hid_id", "hid_sw"):
            ks = [r for r in rows if c in r["conds"]]
            if not ks:
                continue
            own = np.mean([r["conds"][c]["label"] == r["host"] for r in ks])
            don = np.mean([r["conds"][c]["label"] == r["donor"] for r in ks])
            oth = np.mean([r["conds"][c]["label"] not in (r["host"], r["donor"]) for r in ks])
            print(f"    lang {c}: host-language {own:.2f}  donor-language {don:.2f}  other {oth:.2f}  (n {len(ks)})")
    if "g13" in S:
        s = S["g13"]; cn = s["conds"]; m = s["npz"]["LG"][:, 0, :, 0] - s["npz"]["LG"][:, 0, :, 1]
        print("S1-b g13 E_vis >= 1.0:", float(m[:, cn.index("vis_id")].mean() - m[:, cn.index("vis_sw")].mean()) >= 1.0)
    if "tf13" in S:
        s = S["tf13"]; cn = s["conds"]; m = s["npz"]["LG"][:, 0, :, 0] - s["npz"]["LG"][:, 0, :, 1]
        print("S1-a tf13 hid_id <= vis_id - 2.0:", float(m[:, cn.index("hid_id")].mean()) <= float(m[:, cn.index("vis_id")].mean()) - 2.0)
    for t, s in S.items():
        rows = [r for r in s["lang_rows"] if "vis_id" in r["conds"]]
        print("S1-c", t, "visible own-passage language rate", round(float(np.mean([r["conds"]["vis_id"]["label"] == r["host"] for r in rows])), 2), ">= 0.6")


# ====================================================================================================================== registered analysis
LADDER = ["g13", "h241", "h121", "h61", "h31"]
NSOFT = {"g13": 0, "h241": 1, "h121": 2, "h61": 4, "h31": 8, "tf13": 24}
BOOT, BSEED = 2000, 37399
TH_EVICT, TH_KEEP = 0.25, 0.50            # R < 0.25: evicted; R >= 0.5: retained
LANG_STAY, LANG_FALL = 0.80, 0.50
GATE_PURE = 1.0                           # logits: the pure model's content-specific hidden-arm effect must be >= this with CI lower > 0
TEST_LANG = 0.60                          # S1-c


def load_draw(d, draw, tags):
    out = {}
    for t in tags:
        f = d / f"facts_{t}_{draw}.json"
        if not f.exists():
            continue
        meta = json.load(open(f)); z = np.load(d / f"facts_{t}_{draw}.npz")
        out[t] = dict(meta=meta, LG=z["LG"], DN=z["DN"], D0=z["D0"], SC=z["SC"])
    return out


def margins(x):
    cn = x["meta"]["conds"]; LG = x["LG"]                 # [items, gaps, conds, 5]
    return {c: LG[:, :, k, 0] - LG[:, :, k, 1] for k, c in enumerate(cn)}


def item_stats(M):
    """per-item values (mean over gaps) of every registered quantity for one model: dict name -> [items]."""
    g = lambda a: a.mean(1)  # noqa: E731
    o = {"C_hid": g(M["hid_rswm"] - M["hid_sw"]), "C_vis": g(M["vis_rswm"] - M["vis_sw"]),
         "E_hid": g(M["hid_id"] - M["hid_sw"]), "E_vis": g(M["vis_id"] - M["vis_sw"]),
         "Erand_hid": g(M["hid_id"] - M["hid_rswm"]), "Erand_vis": g(M["vis_id"] - M["vis_rswm"]),
         "dial_hid": g((M["hid_d2"] - M["hid_id"]) - (M["hid_rd2m"] - M["hid_id"])), "dial_vis": g((M["vis_d2"] - M["vis_id"]) - (M["vis_rd2m"] - M["vis_id"])),
         "hide_cost": g(M["vis_id"] - M["hid_id"]), "m_vis_id": g(M["vis_id"]), "m_hid_id": g(M["hid_id"]), "m_hid_dist": g(M["hid_dist"]),
         "pctx_vis": g((M["vis_id"] > 0).astype(float)), "pctx_hid": g((M["hid_id"] > 0).astype(float)), "pctx_dist": g((M["hid_dist"] > 0).astype(float))}
    for gi in range(M["vis_id"].shape[1]):
        o[f"C_hid_g{gi}"] = M["hid_rswm"][:, gi] - M["hid_sw"][:, gi]
        o[f"pctx_vis_g{gi}"] = (M["vis_id"][:, gi] > 0).astype(float)
    return o


def boot_idx(n, B=BOOT, seed=BSEED):
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(B, n))


def ci(x, q=(2.5, 97.5)):
    return [float(np.percentile(x, q[0])), float(np.percentile(x, q[1]))]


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


def fact_block(D, tags):
    """D = {tag: item_stats}; items are the same facts in every model.  Returns point values, CIs, ratios, classes."""
    n = len(next(iter(D.values()))["C_hid"])
    idx = boot_idx(n)
    res = {"n_items": n, "models": {}}
    for t in tags:
        st = D[t]
        res["models"][t] = {k: {"mean": float(v.mean()), "ci": ci(v[idx].mean(1))} for k, v in st.items() if not k.endswith(tuple(f"_g{i}" for i in range(3))) or k.startswith("C_hid_g") or k.startswith("pctx_vis_g")}
    base = D["g13"]["C_hid"]
    res["gate_pure"] = bool(base.mean() >= GATE_PURE and ci(base[idx].mean(1))[0] > 0)
    Rpt = {}
    for t in LADDER[1:]:
        if t not in D:
            continue
        r = NSOFT[t]
        Rpt[r] = float(D[t]["C_hid"].mean() / base.mean())
        bs = D[t]["C_hid"][idx].mean(1) / base[idx].mean(1)
        res["models"][t]["R_hid"] = {"mean": Rpt[r], "ci": ci(bs), "class": classify(Rpt[r])}
        for key, name in (("C_vis", "R_vis"), ("dial_hid", "R_dial_hid")):
            b = D["g13"][key].mean()
            res["models"][t][name] = {"mean": float(D[t][key].mean() / b) if abs(b) > 1e-9 else None}
    res["verdict"] = fact_verdict(Rpt, res["gate_pure"]) if all(r in Rpt for r in (1, 2, 4, 8)) else "INCOMPLETE"
    return res


def lang_rates(rows, cond, which):
    """per query: mean over the two directions of the indicator label == host / donor language; returns array [queries]."""
    qs = sorted({r["q"] for r in rows}); out = []
    for q in qs:
        rr = [r for r in rows if r["q"] == q and cond in r["conds"]]
        out.append(np.mean([r["conds"][cond]["label"] == r[which] for r in rr]))
    return np.array(out)


def lang_block(d, draw, tags, kind="genre"):
    res = {"models": {}}
    X = {}
    for t in tags:
        f = d / f"{kind}_{t}_{draw}.json"
        if f.exists():
            X[t] = json.load(open(f))["lang_rows"]
    if "g13" not in X:
        return {"verdict": "NO-DATA"}
    nq = len(lang_rates(X["g13"], "hid_id", "donor"))
    idx = boot_idx(nq, seed=BSEED + 1)
    L = {}
    for t, rows in X.items():
        own = lang_rates(rows, "vis_id", "host")
        r = {"own_passage_visible": {"mean": float(own.mean()), "ci": ci(own[idx].mean(1))}, "testable": bool(own.mean() >= TEST_LANG)}
        if t != "tf13":
            hid_sw = lang_rates(rows, "hid_sw", "donor"); hid_id = lang_rates(rows, "hid_id", "donor"); vis_sw = lang_rates(rows, "vis_sw", "donor"); vis_id = lang_rates(rows, "vis_id", "donor")
            hid_dist = lang_rates(rows, "hid_dist", "donor")
            L[t] = {"L_hid": hid_sw - hid_id, "L_vis": vis_sw - vis_id}
            r.update({k: {"mean": float(v.mean()), "ci": ci(v[idx].mean(1))} for k, v in (("donor_lang_hid_sw", hid_sw), ("donor_lang_hid_id", hid_id), ("donor_lang_vis_sw", vis_sw),
                                                                                      ("donor_lang_vis_id", vis_id), ("donor_lang_hid_dist", hid_dist), ("L_hid", L[t]["L_hid"]), ("L_vis", L[t]["L_vis"]))})
        res["models"][t] = r
    b = L["g13"]["L_hid"]
    res["gate_pure"] = bool(res["models"]["g13"]["testable"] and b.mean() > 0 and ci(b[idx].mean(1))[0] > 0)
    for t in LADDER[1:]:
        if t in L and abs(b.mean()) > 1e-9:
            R = float(L[t]["L_hid"].mean() / b.mean())
            res["models"][t]["R_L_hid"] = {"mean": R, "ci": ci(L[t]["L_hid"][idx].mean(1) / np.maximum(b[idx].mean(1), 1e-9)),
                                           "stays": bool(R >= LANG_STAY), "falls": bool(R < LANG_FALL)}
    tested = [t for t in LADDER[1:] if t in res["models"] and res["models"][t]["testable"] and "R_L_hid" in res["models"][t]]
    res["tested_rungs"] = tested
    if not res["gate_pure"]:
        res["verdict"] = "NOT-TESTABLE"
    elif tested and all(res["models"][t]["R_L_hid"]["stays"] for t in tested):
        res["verdict"] = "STAYS"
    elif tested and any(res["models"][t]["R_L_hid"]["falls"] for t in tested):
        res["verdict"] = "FALLS"
    else:
        res["verdict"] = "MIXED"
    return res


def principle(fact_v, lang_v):
    if fact_v in ("NOT-TESTABLE", "INCOMPLETE"):
        return "NOT-TESTABLE"
    if fact_v == "NO-EVICTION":
        return "NOT-SUPPORTED (state keeps the fact at 8 softmax layers)"
    if fact_v in ("STEP", "GRADUAL"):
        if lang_v == "STAYS":
            return f"SUPPORTED ({fact_v.lower()} form; language stays)"
        if lang_v == "FALLS":
            return "NOT-SUPPORTED as a content-type split (language falls with the fact: capacity share)"
        if lang_v == "NOT-TESTABLE":
            return f"PARTLY ({fact_v.lower()} eviction of the fact; language arm not testable)"
        return f"PARTLY ({fact_v.lower()} eviction of the fact; language mixed)"
    return "MIXED"


def scored(d, tags):
    out = {"draws": {}}
    lines = []
    ps = {}
    for draw in ("A", "B"):
        X = load_draw(d, draw, tags)
        if "g13" not in X:
            continue
        subj = [tuple((i["rel"], i["subject"])) for i in X["g13"]["meta"]["items"]]
        for t in X:
            assert [tuple((i["rel"], i["subject"])) for i in X[t]["meta"]["items"]] == subj, ("items differ", t)
        D = {t: item_stats(margins(X[t])) for t in X if t != "tf13"}
        if "tf13" in X:
            Mt = margins(X["tf13"])
            D["tf13"] = {"hide_cost": (Mt["vis_id"] - Mt["hid_id"]).mean(1), "pctx_vis": (Mt["vis_id"] > 0).mean(1).astype(float), "pctx_hid": (Mt["hid_id"] > 0).mean(1).astype(float)}
        fb = fact_block({t: D[t] for t in D if t != "tf13"}, [t for t in LADDER if t in D])
        if "tf13" in D:
            idx = boot_idx(len(subj))
            fb["tf13_hide_cost"] = {"mean": float(D["tf13"]["hide_cost"].mean()), "ci": ci(D["tf13"]["hide_cost"][idx].mean(1)), "ok_ge_2": bool(D["tf13"]["hide_cost"].mean() >= 2.0),
                                    "pctx_vis": float(D["tf13"]["pctx_vis"].mean()), "pctx_hid": float(D["tf13"]["pctx_hid"].mean())}
        lb = lang_block(d, draw, tags)
        out["draws"][draw] = {"facts": fb, "lang": lb, "principle": principle(fb["verdict"], lb["verdict"])}
        ps[draw] = out["draws"][draw]["principle"]
        lines.append(f"=== draw {draw}: {fb['n_items']} items; facts verdict {fb['verdict']}; gate_pure {fb['gate_pure']}; language verdict {lb['verdict']}; principle: {out['draws'][draw]['principle']}")
        for t in LADDER:
            if t not in fb["models"]:
                continue
            m_ = fb["models"][t]
            lines.append(f"  {t:5s} softmax {NSOFT[t]}: C_hid {m_['C_hid']['mean']:+.2f} {m_['C_hid']['ci']}  R_hid {m_.get('R_hid', {}).get('mean', 1.0):.2f} {m_.get('R_hid', {}).get('ci', '')} {m_.get('R_hid', {}).get('class', '')}"
                         f" | C_vis {m_['C_vis']['mean']:+.2f} | E_hid {m_['E_hid']['mean']:+.2f} Erand_hid {m_['Erand_hid']['mean']:+.2f} | P_ctx vis {m_['pctx_vis']['mean']:.2f} hid {m_['pctx_hid']['mean']:.2f} dist {m_['pctx_dist']['mean']:.2f}"
                         f" | dial_hid {m_['dial_hid']['mean']:+.2f} dial_vis {m_['dial_vis']['mean']:+.2f}")
        if "tf13_hide_cost" in fb:
            lines.append(f"  tf13 hide cost {fb['tf13_hide_cost']}")
        for t in LADDER:
            mm = lb["models"].get(t) if "models" in lb else None
            if mm:
                lines.append(f"  lang {t:5s}: own-passage {mm['own_passage_visible']['mean']:.2f} testable {mm['testable']} | " + (f"L_hid {mm['L_hid']['mean']:+.2f} {mm['L_hid']['ci']} R_L {mm.get('R_L_hid', {}).get('mean', 1.0):.2f} | donor-lang hid_sw {mm['donor_lang_hid_sw']['mean']:.2f} hid_id {mm['donor_lang_hid_id']['mean']:.2f} hid_dist {mm['donor_lang_hid_dist']['mean']:.2f} | L_vis {mm['L_vis']['mean']:+.2f}" if 'L_hid' in mm else ""))
    if len(ps) == 2:
        fa, fb_ = (out["draws"][x]["facts"]["verdict"] for x in "AB")
        la, lb_ = (out["draws"][x]["lang"]["verdict"] for x in "AB")
        out["facts_verdict"] = fa if fa == fb_ else f"DRAW-DEPENDENT ({fa} / {fb_})"
        out["lang_verdict"] = la if la == lb_ else f"DRAW-DEPENDENT ({la} / {lb_})"
        out["principle"] = ps["A"] if ps["A"] == ps["B"] else f"DRAW-DEPENDENT (A: {ps['A']}; B: {ps['B']})"
        lines.append(f"=== both draws: facts {out['facts_verdict']}; language {out['lang_verdict']}; principle: {out['principle']}")
    json.dump(out, open(d / "an_scored.json", "w"), indent=1, default=float)
    open(d / "an_scored.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def ea(d):
    """readout 2: stored (write survival) and used (read weight on the fact span vs matched filler windows), per rung, per draw; bootstrap over items."""
    out, lines = {}, []
    for draw in ("A", "B"):
        R = {}
        for t in LADDER:
            f = d / f"ea_{t}_{draw}.json"
            if not f.exists():
                continue
            meta = json.load(open(f)); z = np.load(d / f"ea_{t}_{draw}.npz")
            rows = meta["rows"]; ni = len({r["item"] for r in rows}); ng = len(meta["gaps"])
            sm = np.array([meta["slow_mask"][str(l)] for l in meta["layers"]]).astype(bool)           # [L, H]
            shp = lambda x: x.reshape(ni, ng, *x.shape[1:])  # noqa: E731
            Wf, Wc, Wall, Sf, Sc = (shp(z[k]) for k in ("Wf", "Wc", "Wall", "Sf", "Sc"))       # [items, gaps, L, H]
            idx = boot_idx(ni, seed=BSEED + 7)
            def stat(fn):
                per = np.array([fn(i) for i in range(ni)])
                return {"mean": float(per.mean()), "ci": ci(per[idx].mean(1))}
            res = {}
            for gi, g in enumerate(meta["gaps"]):
                res[f"gap{g}"] = {
                    "enrich_all": stat(lambda i: Wf[i, gi].sum() / max(Wc[i, gi].sum(), 1e-12)),
                    "enrich_slow": stat(lambda i: Wf[i, gi][sm].sum() / max(Wc[i, gi][sm].sum(), 1e-12)),
                    "fact_share_of_read": stat(lambda i: Wf[i, gi].sum() / max(Wall[i, gi].sum(), 1e-12)),
                    "surv_mean": stat(lambda i: Sf[i, gi].mean()),
                    "alive_frac_ge_0.1": stat(lambda i: float((Sf[i, gi] >= 0.1).mean())),
                    "surv_ratio_fact_vs_ctrl": stat(lambda i: Sf[i, gi].mean() / max(Sc[i, gi].mean(), 1e-12))}
            res["identity_err"] = meta["identity_max_rel_err_first_item"]
            R[t] = res
            lines.append(f"  draw {draw} {t:5s} (softmax {NSOFT[t]}): " + " | ".join(
                f"gap {g}: enrich {res[f'gap{g}']['enrich_all']['mean']:.2f} {np.round(res[f'gap{g}']['enrich_all']['ci'], 2).tolist()}, slow {res[f'gap{g}']['enrich_slow']['mean']:.2f}, fact-share {res[f'gap{g}']['fact_share_of_read']['mean']:.4f}, surv {res[f'gap{g}']['surv_mean']['mean']:.3f}, alive>=0.1 {res[f'gap{g}']['alive_frac_ge_0.1']['mean']:.2f}, surv fact/ctrl {res[f'gap{g}']['surv_ratio_fact_vs_ctrl']['mean']:.2f}" for g in meta["gaps"]) + f" | identity err {res['identity_err']:.1e}")
        out[draw] = R
    json.dump(out, open(d / "an_ea.json", "w"), indent=1)
    open(d / "an_ea.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


def echo(d):
    """POST HOC (addendum B): donor-name echo.  In the genre rows with host = prose and donor = code, does the continuation contain the donor snippet's function / class name
    (a content item with no relation to the host passage)?  E = P(echo | hid_sw) - P(echo | hid_id) per pair; ratio to g13.  Same bootstrap over pairs."""
    import re
    from experiments.ladders.masked_state_swap_pilot import passages as DD
    out, lines = {}, []
    for draw in ("A", "B"):
        names = {q: re.search(r"(?:def|class) (\w+)", c).group(1) for q, c, p in DD.passages_genre(draw)}
        R = {}
        for t in LADDER:
            f = d / f"genre_{t}_{draw}.json"
            if not f.exists():
                continue
            rows = [r for r in json.load(open(f))["lang_rows"] if r["host"] == "prose"]
            qs = sorted(r["q"] for r in rows)
            hit = lambda c: np.array([float(names[r["q"]].lower() in r["conds"][c]["text"].lower()) for r in sorted(rows, key=lambda r: r["q"])])  # noqa: E731
            hs, hi, vs, vi, hd = hit("hid_sw"), hit("hid_id"), hit("vis_sw"), hit("vis_id"), hit("hid_dist")
            idx = boot_idx(len(qs), seed=BSEED + 3)
            R[t] = {k: {"mean": float(v.mean()), "ci": ci(v[idx].mean(1))} for k, v in (("echo_hid_sw", hs), ("echo_hid_id", hi), ("echo_vis_sw", vs), ("echo_vis_id", vi), ("echo_hid_dist", hd), ("E_hid", hs - hi), ("E_vis", vs - vi))}
            R[t]["n_pairs"] = len(qs)
        if "g13" in R and R["g13"]["E_hid"]["mean"] > 0:
            for t in LADDER[1:]:
                if t in R:
                    R[t]["R_E_hid"] = R[t]["E_hid"]["mean"] / R["g13"]["E_hid"]["mean"]
        out[draw] = R
        for t, r in R.items():
            lines.append(f"  draw {draw} {t:5s}: echo hid_sw {r['echo_hid_sw']['mean']:.2f} hid_id {r['echo_hid_id']['mean']:.2f} hid_dist {r['echo_hid_dist']['mean']:.2f} | E_hid {r['E_hid']['mean']:+.2f} {np.round(r['E_hid']['ci'], 2).tolist()} R {r.get('R_E_hid', 1.0):.2f} | vis_sw {r['echo_vis_sw']['mean']:.2f} vis_id {r['echo_vis_id']['mean']:.2f} (n {r['n_pairs']})")
    json.dump(out, open(d / "an_echo.json", "w"), indent=1)
    open(d / "an_echo.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "echo":
        echo(Path(sys.argv[2]) if len(sys.argv) > 2 else OUT); sys.exit(0)
    if cmd == "ea":
        ea(Path(sys.argv[2]) if len(sys.argv) > 2 else OUT); sys.exit(0)
    if cmd == "scored":
        d = Path(sys.argv[2]) if len(sys.argv) > 2 else OUT
        scored(d, sys.argv[3].split(",") if len(sys.argv) > 3 else TAGS)
    else:
        {"known": known, "screen": screen}[cmd]()
