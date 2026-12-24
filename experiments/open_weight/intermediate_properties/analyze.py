"""pub43 ZP2 analysis (registered; [record ZP2, not released] sections 4-6).  Text and numpy only; run as a CPU job or on a login node.
  python experiments/open_weight/intermediate_properties/analyze.py pilot  DIR  TAG...      -> screen table of the unscored pilot (host rows, E_alt and paired accuracy per arm and variant), variants_<tag>.json, arms_<tag>.json (fall-back rule)
  python experiments/open_weight/intermediate_properties/analyze.py score  DIR  TAG...      -> the registered analysis of the scored draws (files DIR/<tag>_d1.json, <tag>_d2.json)   -> DIR/an_scored.{json,txt}
  python experiments/open_weight/intermediate_properties/analyze.py selfcheck               -> each verdict string of every claim is reachable on a synthetic label table (machinery check, no data)
Cells: (model, arm, draw); the arm `sa3` is split by query kind into sa3k (key), sa3a (agg), sa3c (ctl).  y = c_S - c_kv (positive = state).
Bootstrap (exactly as coded): sources and queries are resampled INDEPENDENTLY with replacement (cross design); the same (S*, J*) draw is used for every cell of the same grid shape (n_src x n_query) within a (model, draw),
so arms with matched content (lang / scr / rus / case / sa3k / sa3a / cnt / reg, 24 x 4) are coupled; draws d1 and d2 use independent streams; B = 2000, seed 43298; 95 % percentile CIs."""
import json, sys
from pathlib import Path
import numpy as np

MODELS = ["olmo_base", "olmo_sft", "q4_base", "q4_chat", "q9_chat"]
QWEN = ["q4_base", "q4_chat", "q9_chat"]
B_BOOT, SEED_B = 2000, 43298
E_MIN, ACC_MIN = 1.0, 0.75
ROWS_A = ["host", "sub", "kv", "both", "same", "rand"]
ROWS_B = ["host", "sub", "kv", "both"]
CELLS_ARMS = ["lang", "scr", "rus", "case", "scr8", "case8", "cnt", "sa3k", "sa3a", "sa3c", "topic", "reg"]


# ------------------------------------------------------------------------------------------------------------------ data
def M(rec):
    return rec[0] - rec[1]


def load_cell_units(R, arm, v):
    base = "sa3" if arm.startswith("sa3") else arm
    key = f"{base}.v{v}"
    T = R["types"].get(key)
    if T is None:
        return None
    units = T["units"]
    if arm.startswith("sa3"):
        kind = {"sa3k": "key", "sa3a": "agg", "sa3c": "ctl"}[arm]
        units = [u for u in units if u.get("kind") == kind]
    return units


def grid(units):
    """-> dict name -> array [n_src, n_q] (name: 'A.host', ..., 'B.host', ..., 'M.randn'), and leak array."""
    ss = sorted({u["s"] for u in units})
    sid = {s: i for i, s in enumerate(ss)}
    js = sorted({u["j"] for u in units})
    jid = {j: i for i, j in enumerate(js)}
    ns, nq = len(ss), len(js)
    G = {}
    names = [("A", r) for r in ROWS_A] + [("B", r) for r in ROWS_B] + [("M", "randn")]
    for tag, r in names:
        G[f"{tag}.{r}"] = np.full((ns, nq), np.nan)
    G["leak"] = np.zeros((ns, nq))
    for u in units:
        i, j = sid[u["s"]], jid[u["j"]]
        for tag, r in names:
            G[f"{tag}.{r}"][i, j] = M(u[tag][r])
        G["leak"][i, j] = float(u.get("leakA", 0))
    for k, v in G.items():
        assert not np.isnan(v).any(), (k, "incomplete grid")
    return G


def wmean(x, W):
    return float((x * W).sum() / W.sum())


def stats(G, W):
    """registered normaliser E = mean(M_hostA - M_bothA); E_alt = mean(M_hostA - M_hostB); closures are ratios of weighted means."""
    h, hb = G["A.host"], G["B.host"]
    E = wmean(h - G["A.both"], W)
    Ea = wmean(h - hb, W)
    acc = wmean((h > hb).astype(float), W)
    out = dict(E=E, E_alt=Ea, acc=acc)
    for nm, r in (("S", "sub"), ("kv", "kv"), ("same", "same"), ("rand", "rand")):
        out["c_" + nm] = wmean(h - G["A." + r], W) / E if abs(E) > 1e-9 else np.nan
    out["c_randn"] = wmean(h - G["M.randn"], W) / E if abs(E) > 1e-9 else np.nan
    out["y"] = out["c_S"] - out["c_kv"]
    out["ins_S"] = wmean(G["B.sub"] - hb, W) / Ea if abs(Ea) > 1e-9 else np.nan
    out["ins_kv"] = wmean(G["B.kv"] - hb, W) / Ea if abs(Ea) > 1e-9 else np.nan
    for nm, r in (("S", "sub"), ("kv", "kv")):
        out["cp_" + nm] = wmean(h - G["A." + r], W) / Ea if abs(Ea) > 1e-9 else np.nan                    # E_alt-normalised closure (V_alt)
    out["yp"] = out["cp_S"] - out["cp_kv"]
    out["leak"] = wmean(G["leak"], W)
    return out


def label(st, arm, model, alt=False):
    """registered cell label.  testable: E >= 1 and paired accuracy >= 0.75 (alt: E_alt >= 1 and acc >= 0.75)."""
    e = st["E_alt"] if alt else st["E"]
    if not (e >= E_MIN and st["acc"] >= ACC_MIN):
        return "NOT_TESTABLE"
    cS, ck = (st["cp_S"], st["cp_kv"]) if alt else (st["c_S"], st["c_kv"])
    if cS >= 0.5 and cS - ck >= 0.3:
        if arm != "lang" and model in QWEN and not (st["c_randn"] <= cS / 2 + 1e-12):
            return "STATE_UNSPECIFIC"                                             # Qwen: matched (norm) random control must be <= c_S / 2 for any state claim other than the language control
        return "STATE"
    if ck >= 0.5 and ck - cS >= 0.3:
        return "ATT"
    if cS <= 0.3 and ck <= 0.3:
        return "REDUNDANT"
    return "MIXED"


def draws(shape, draw, B, seed=SEED_B):
    ns, nq = shape
    out = []
    for b in range(B):
        r = np.random.default_rng([seed, draw, b])
        cs = np.bincount(r.integers(ns, size=ns), minlength=ns).astype(float)
        cj = np.bincount(r.integers(nq, size=nq), minlength=nq).astype(float)
        out.append(cs[:, None] * cj[None, :])
    return out


def cell(G, arm, model, draw, B=B_BOOT, seed=SEED_B):
    ns, nq = G["A.host"].shape
    pt = stats(G, np.ones((ns, nq)))
    lab = label(pt, arm, model)
    lab_alt = label(pt, arm, model, alt=True)
    bs = [stats(G, W) for W in draws((ns, nq), draw, B, seed)]
    labs = [label(s, arm, model) for s in bs]
    labs_alt = [label(s, arm, model, alt=True) for s in bs]
    res = dict(n_src=ns, n_q=nq, **{k: (None if (isinstance(v, float) and np.isnan(v)) else float(v)) for k, v in pt.items()}, label=lab, label_alt=lab_alt)

    def ci(k):
        v = np.array([s[k] for s in bs if s["E"] > 0.25 and not np.isnan(s[k])])
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))] if len(v) >= 100 else None
    for k in ("c_S", "c_kv", "y", "c_randn", "c_rand", "c_same", "E", "E_alt"):
        res["ci_" + k] = ci(k)
    res["label_share"] = float(np.mean([l == lab for l in labs]))
    res["label_alt_share"] = float(np.mean([l == lab_alt for l in labs_alt]))
    res["gate_share"] = float(np.mean([l != "NOT_TESTABLE" for l in labs]))
    res["ctl_clean"] = bool(pt["c_randn"] is not None and not np.isnan(pt["c_randn"]) and pt["c_randn"] <= max(pt["c_S"], 0) / 2)
    return res, labs, bs


def pair_label(l1, l2):
    if "NOT_TESTABLE" in (l1, l2):
        return "NOT_TESTABLE"
    return l1 if l1 == l2 else "UNSTABLE"


# ------------------------------------------------------------------------------------------------------------------ verdict machinery (pure functions of pair labels / flip flags)
def holders(pair, arm, pred, models=MODELS):
    h = [m for m in models if pred(pair.get((m, arm), "NOT_TESTABLE"))]
    nt = [m for m in models if pair.get((m, arm), "NOT_TESTABLE") == "NOT_TESTABLE"]
    return h, nt


def status(pair, arm, pred, need=3, models=MODELS):
    h, nt = holders(pair, arm, pred, models)
    if len(h) >= need:
        return "SUPPORT"
    if len(h) + len(nt) < need:
        return "FAIL"
    return "OPEN"


def n_testable(pair, arm, models=MODELS):
    return sum(1 for m in models if pair.get((m, arm), "NOT_TESTABLE") != "NOT_TESTABLE")


IS_STATE = lambda l: l == "STATE"
IS_ATT = lambda l: l == "ATT"
NOT_STATE_T = lambda l: l in ("ATT", "REDUNDANT", "MIXED", "STATE_UNSPECIFIC")


def verdicts(pair, flipm):
    """pair[(model, arm)] = pair label; flipm[model] = True iff the registered per-model flip clause holds (both draws).  Arms: scr, rus, case_eff (case or case8), cnt, sa3k, sa3a, topic, reg, lang."""
    V = {}
    # H-script (EC-1 / M-mode)
    s = status(pair, "scr", IS_STATE)
    V["SCRIPT"] = "SCRIPT_STATE" if s == "SUPPORT" else ("UNDERPOWERED" if n_testable(pair, "scr") < 3 else ("SCRIPT_NOT_STATE" if s == "FAIL" else "SCRIPT_OPEN"))
    lex = [m for m in QWEN if NOT_STATE_T(pair.get((m, "scr"), "NOT_TESTABLE")) and IS_STATE(pair.get((m, "rus"), "NOT_TESTABLE"))]
    V["LEXICAL_NOT_MODE"] = len(lex) >= 2
    # H-case
    s = status(pair, "case_eff", IS_STATE)
    V["CASE"] = "CASE_STATE" if s == "SUPPORT" else ("UNDERPOWERED" if n_testable(pair, "case_eff") < 3 else ("CASE_NOT_STATE" if s == "FAIL" else "CASE_OPEN"))
    # H-count (NA-1 vs SA-3)
    ns_ = status(pair, "cnt", lambda l: l in ("ATT", "REDUNDANT"))
    st_ = status(pair, "cnt", IS_STATE)
    V["COUNT"] = ("COUNT_NOT_STATE" if ns_ == "SUPPORT" else "COUNT_STATE" if st_ == "SUPPORT" else "UNDERPOWERED" if n_testable(pair, "cnt") < 3 else "COUNT_MIXED")
    # H-SA3 (keyed vs aggregate)
    ka, ks, ag = status(pair, "sa3k", IS_ATT), status(pair, "sa3k", IS_STATE), status(pair, "sa3a", IS_STATE)
    nflip = sum(1 for m in MODELS if flipm.get(m))
    if n_testable(pair, "sa3k") < 3:
        V["SA3"] = "UNDERPOWERED"
    elif ka == "SUPPORT" and ag == "SUPPORT" and nflip >= 3:
        V["SA3"] = "SA3_FLIP"
    elif ks == "SUPPORT" and ag == "SUPPORT":
        V["SA3"] = "SA3_STATE_BOTH"
    elif ka == "SUPPORT" and ag != "SUPPORT":
        V["SA3"] = "SA3_ATT_BOTH" if status(pair, "sa3a", IS_ATT) == "SUPPORT" else "SA3_KEY_ATT_AGG_OTHER"
    else:
        V["SA3"] = "SA3_MIXED"
    # H-passage properties (audit 7.3 #1): topic and register
    for arm, nm in (("topic", "TOPIC"), ("reg", "REGISTER")):
        hq = [m for m in QWEN if IS_STATE(pair.get((m, arm), "NOT_TESTABLE"))]
        nq_ = [m for m in QWEN if NOT_STATE_T(pair.get((m, arm), "NOT_TESTABLE"))]
        h, _ = holders(pair, arm, IS_STATE)
        tq = sum(1 for m in QWEN if pair.get((m, arm), "NOT_TESTABLE") != "NOT_TESTABLE")
        if len(h) >= 3 and len(hq) >= 2:
            V[nm] = f"{nm}_STATE"
        elif len(nq_) >= 2:
            V[nm] = f"{nm}_NOT_STATE_QWEN"
        elif n_testable(pair, arm) < 3 or tq < 2:
            V[nm] = "UNDERPOWERED"
        else:
            V[nm] = f"{nm}_OPEN"
    V["PASSAGE"] = ("PASSAGE_PROPERTIES" if V["TOPIC"] == "TOPIC_STATE" and V["REGISTER"] == "REGISTER_STATE" else
                    "LANGUAGE_ONLY" if (V["TOPIC"] == "TOPIC_NOT_STATE_QWEN" or V["REGISTER"] == "REGISTER_NOT_STATE_QWEN") else "PASSAGE_OPEN")
    V["CONTROL"] = "LANG_CONTROL_OK" if status(pair, "lang", IS_STATE) == "SUPPORT" else "LANG_CONTROL_FAILED"
    return V


# ------------------------------------------------------------------------------------------------------------------ score
def run_score(dirp, tags):
    dirp = Path(dirp)
    cells, labs_all, flip_ci = {}, {}, {}
    cases = {}
    for tag in tags:
        for d in (1, 2):
            f = dirp / f"{tag}_d{d}.json"
            if not f.exists():
                continue
            R = json.load(open(f))
            vs = json.load(open(dirp / f"variants_{tag}.json")) if (dirp / f"variants_{tag}.json").exists() else {}
            for arm in CELLS_ARMS:
                v = int(vs.get("sa3" if arm.startswith("sa3") else arm, 0))
                units = load_cell_units(R, arm, v)
                if not units:
                    continue
                G = grid(units)
                res, labs, bs = cell(G, arm, tag, d, B_BOOT, SEED_B)
                res["variant"] = v
                cells[(tag, arm, d)] = res
                labs_all[(tag, arm, d)] = labs
                cases[(tag, arm, d)] = (G, bs)
    # pair labels
    pair = {}
    for tag in tags:
        for arm in CELLS_ARMS:
            c1, c2 = cells.get((tag, arm, 1)), cells.get((tag, arm, 2))
            if c1 is None or c2 is None:
                continue
            pair[(tag, arm)] = pair_label(c1["label"], c2["label"])
    # case_eff: case k = 1 where testable in both draws, else the fall-back case8
    for tag in tags:
        p1 = pair.get((tag, "case"), "NOT_TESTABLE")
        p8 = pair.get((tag, "case8"), None)
        pair[(tag, "case_eff")] = p1 if p1 != "NOT_TESTABLE" or p8 is None else p8
    # flip per model: y_agg - y_key (paired: same coupled draws)
    flipm, flipinfo = {}, {}
    for tag in tags:
        ok = True
        info = {}
        for d in (1, 2):
            if (tag, "sa3k", d) not in cells or (tag, "sa3a", d) not in cells:
                ok = False
                continue
            ck, ca = cells[(tag, "sa3k", d)], cells[(tag, "sa3a", d)]
            _, bk = cases[(tag, "sa3k", d)]
            _, ba = cases[(tag, "sa3a", d)]
            diff = np.array([a["y"] - k["y"] for a, k in zip(ba, bk) if a["E"] > 0.25 and k["E"] > 0.25 and not np.isnan(a["y"]) and not np.isnan(k["y"])])
            pt = ca["y"] - ck["y"]
            lo = float(np.percentile(diff, 2.5)) if len(diff) >= 100 else None
            info[d] = dict(flip=pt, ci=[lo, float(np.percentile(diff, 97.5)) if lo is not None else None])
            both_testable = ck["label"] != "NOT_TESTABLE" and ca["label"] != "NOT_TESTABLE"
            if not (both_testable and pt >= 0.5 and lo is not None and lo > 0):
                ok = False
        flipm[tag], flipinfo[tag] = ok, info
    V = verdicts(pair, flipm)
    # robustness: resample-level verdicts (labels recomputed from the resample; the CI clause of the flip rule dropped)
    rv = {}
    nb = B_BOOT
    for b in range(nb):
        pr = {}
        for tag in tags:
            for arm in CELLS_ARMS:
                l1, l2 = labs_all.get((tag, arm, 1)), labs_all.get((tag, arm, 2))
                if l1 is None or l2 is None:
                    continue
                pr[(tag, arm)] = pair_label(l1[b], l2[b])
        for tag in tags:
            p1 = pr.get((tag, "case"), "NOT_TESTABLE")
            p8 = pr.get((tag, "case8"), None)
            pr[(tag, "case_eff")] = p1 if p1 != "NOT_TESTABLE" or p8 is None else p8
        fm = {}
        for tag in tags:
            ok = True
            for d in (1, 2):
                if (tag, "sa3k", d) not in cases or (tag, "sa3a", d) not in cases:
                    ok = False
                    continue
                k, a_ = cases[(tag, "sa3k", d)][1][b], cases[(tag, "sa3a", d)][1][b]
                if not (labs_all[(tag, "sa3k", d)][b] != "NOT_TESTABLE" and labs_all[(tag, "sa3a", d)][b] != "NOT_TESTABLE" and a_["y"] - k["y"] >= 0.5):
                    ok = False
            fm[tag] = ok
        vv = verdicts(pr, fm)
        for k_, s_ in vv.items():
            rv.setdefault(k_, {}).setdefault(s_, 0)
            rv[k_][s_] += 1
    rob = {k: {s_: n / nb for s_, n in d.items()} for k, d in rv.items()}
    # other seeds (CI clause changes only): recompute flip clause under 30 seeds
    seeds_V = {}
    for sd in range(43250, 43280):
        fm = {}
        for tag in tags:
            ok = True
            for d in (1, 2):
                if (tag, "sa3k", d) not in cases:
                    ok = False
                    continue
                Gk, _ = cases[(tag, "sa3k", d)]
                Ga, _ = cases[(tag, "sa3a", d)] if (tag, "sa3a", d) in cases else (None, None)
                if Ga is None:
                    ok = False
                    continue
                ns, nq = Gk["A.host"].shape
                diffs = []
                for W in draws((ns, nq), d, 400, sd):
                    a_, k_ = stats(Ga, W), stats(Gk, W)
                    if a_["E"] > 0.25 and k_["E"] > 0.25:
                        diffs.append(a_["y"] - k_["y"])
                lo = np.percentile(diffs, 2.5) if len(diffs) >= 100 else None
                c_k, c_a = cells[(tag, "sa3k", d)], cells[(tag, "sa3a", d)]
                if not (c_k["label"] != "NOT_TESTABLE" and c_a["label"] != "NOT_TESTABLE" and c_a["y"] - c_k["y"] >= 0.5 and lo is not None and lo > 0):
                    ok = False
            fm[tag] = ok
        seeds_V[sd] = verdicts(pair, fm)["SA3"]
    out = dict(cells={f"{t}|{a}|d{d}": c for (t, a, d), c in cells.items()}, pair={f"{t}|{a}": p for (t, a), p in pair.items()}, flip={t: dict(ok=flipm[t], info=flipinfo[t]) for t in tags},
               verdicts=V, robustness_resample=rob, sa3_verdict_under_30_seeds={str(k): v for k, v in seeds_V.items()})
    (dirp / "an_scored.json").write_text(json.dumps(out, indent=1, default=float))
    lines = []
    for (t, a, d), c in sorted(cells.items(), key=lambda x: (x[0][1], x[0][0], x[0][2])):
        f = lambda x: "  na" if x is None or np.isnan(x) else f"{x:6.2f}"
        lines.append(f"{a:6s} {t:9s} d{d} v{c['variant']} n={c['n_src']}x{c['n_q']} E {f(c['E'])} Ealt {f(c['E_alt'])} acc {f(c['acc'])} cS {f(c['c_S'])} ckv {f(c['c_kv'])} y {f(c['y'])} same {f(c['c_same'])} "
                     f"rand {f(c['c_rand'])} randn {f(c['c_randn'])} leak {f(c['leak'])} -> {c['label']:16s} (share {c['label_share']:.2f}; alt {c['label_alt']}, share {c['label_alt_share']:.2f}; gate {c['gate_share']:.2f})")
    lines.append("")
    for (t, a), p in sorted(pair.items(), key=lambda x: (x[0][1], x[0][0])):
        lines.append(f"pair {a:8s} {t:9s} {p}")
    lines.append("")
    for t in tags:
        lines.append(f"flip {t}: ok={flipm[t]} " + " ".join(f"d{d}: {i['flip']:.2f} {i['ci']}" for d, i in flipinfo[t].items()))
    lines.append("")
    lines.append("VERDICTS " + json.dumps(V))
    lines.append("RESAMPLE SHARES " + json.dumps(rob))
    lines.append("SA3 under 30 seeds " + json.dumps({k: v for k, v in seeds_V.items()}))
    (dirp / "an_scored.txt").write_text("\n".join(lines))
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------------ pilot
def run_pilot(dirp, tags):
    dirp = Path(dirp)
    ARMV = {"lang": [0], "scr": [0, 1], "rus": [0, 1], "case": [0, 1], "scr8": [0, 1], "case8": [0, 1], "cnt": [0], "sa3": [0], "topic": [0], "reg": [0]}
    lines = []
    for tag in tags:
        f = dirp / f"{tag}_pilot.json"
        if not f.exists():
            lines.append(f"{tag}: no pilot file")
            continue
        R = json.load(open(f))
        variants, arms_run = {}, {}
        lines.append(f"== {tag}  elapsed {R.get('elapsed_s')} s, fmt {next(iter(R['types'].values()))['fmt'] if R['types'] else None}")
        scr = {}
        for arm, vs in ARMV.items():
            for v in vs:
                T = R["types"].get(f"{arm}.v{v}.host")
                if T is None:
                    continue
                kinds = [None] if arm != "sa3" else ["key", "agg", "ctl"]
                for kd in kinds:
                    us = [u for u in T["units"] if kd is None or u.get("kind") == kd]
                    if not us:
                        continue
                    a_ = np.array([M(u["A"]["host"]) for u in us])
                    b_ = np.array([M(u["B"]["host"]) for u in us])
                    ea, acc = float((a_ - b_).mean()), float((a_ > b_).mean())
                    go = ea >= E_MIN and acc >= ACC_MIN
                    scr[(arm, kd, v)] = go
                    lines.append(f"  host-pass {arm:6s}{'' if kd is None else '/' + kd:5s} v{v}: n={len(us):3d} E_alt {ea:7.2f} acc {acc:4.2f} {'GO' if go else 'no-go'}   M(Xa) {a_.mean():7.2f} M(Xb) {b_.mean():7.2f}")
        for arm in ("scr", "rus", "case"):
            ok = [v for v in (0, 1) if scr.get((arm, None, v))]
            variants[arm] = ok[0] if ok else 0
        for arm in ("scr8", "case8"):
            ok = [v for v in (0, 1) if scr.get((arm, None, v))]
            variants[arm] = ok[0] if ok else 0
        fb = {"scr8": not any(scr.get(("scr", None, v)) for v in (0, 1)), "case8": not any(scr.get(("case", None, v)) for v in (0, 1))}
        arms = list(["lang", "scr", "rus", "case", "cnt", "sa3", "topic", "reg"]) + [k for k, on in fb.items() if on]
        (dirp / f"variants_{tag}.json").write_text(json.dumps(variants))
        (dirp / f"arms_{tag}.json").write_text(json.dumps(arms))
        lines.append(f"  variants {variants}  fallback arms {[k for k, on in fb.items() if on]}  -> scored arms {arms}")
        for key, T in R["types"].items():
            if key.endswith(".full"):
                us = T["units"]
                if not us:
                    continue
                E = np.mean([M(u["A"]["host"]) - M(u["A"]["both"]) for u in us])
                E_alt = np.mean([M(u["A"]["host"]) - M(u["B"]["host"]) for u in us])
                cS = np.mean([M(u["A"]["host"]) - M(u["A"]["sub"]) for u in us]) / E if abs(E) > 1e-9 else float("nan")
                ck = np.mean([M(u["A"]["host"]) - M(u["A"]["kv"]) for u in us]) / E if abs(E) > 1e-9 else float("nan")
                cs_ = np.mean([M(u["A"]["host"]) - M(u["A"]["same"]) for u in us]) / E if abs(E) > 1e-9 else float("nan")
                crn = np.mean([M(u["A"]["host"]) - M(u["M"]["randn"]) for u in us]) / E if abs(E) > 1e-9 else float("nan")
                lines.append(f"  full {key:12s} n={len(us):3d} E {E:7.2f} E_alt {E_alt:7.2f} cS {cS:6.2f} ckv {ck:6.2f} c_same {cs_:6.2f} c_randn {crn:6.2f}")
    txt = "\n".join(lines)
    (dirp / "pilot_an.txt").write_text(txt)
    print(txt)


# ------------------------------------------------------------------------------------------------------------------ selfcheck
def selfcheck():
    S, A, Rd, Mx, N = "STATE", "ATT", "REDUNDANT", "MIXED", "NOT_TESTABLE"
    allm = lambda arm, lab, ms=MODELS: {(m, arm): lab for m in ms}

    def tbl(**kw):
        p = {}
        for arm, lab in kw.items():
            p.update(allm(arm, lab))
        return p
    base = dict(lang=S, scr=S, rus=S, case_eff=S, cnt=A, sa3k=A, sa3a=S, topic=S, reg=S)
    out = {}
    out["SCRIPT_STATE"] = verdicts(tbl(**base), {})["SCRIPT"]
    out["SCRIPT_NOT_STATE"] = verdicts(tbl(**{**base, "scr": A}), {})["SCRIPT"]
    p = tbl(**base); p.update({(m, "scr"): N for m in MODELS[:3]}); p.update({(m, "scr"): S for m in MODELS[3:]})
    out["UNDERPOWERED"] = verdicts(p, {})["SCRIPT"]
    p = tbl(**base); p.update({(m, "scr"): S for m in MODELS[:2]}); p.update({(m, "scr"): Mx for m in MODELS[2:4]}); p.update({(MODELS[4], "scr"): N})
    out["SCRIPT_OPEN"] = verdicts(p, {})["SCRIPT"]
    out["CASE_STATE"] = verdicts(tbl(**base), {})["CASE"]
    out["CASE_NOT_STATE"] = verdicts(tbl(**{**base, "case_eff": Rd}), {})["CASE"]
    out["COUNT_NOT_STATE"] = verdicts(tbl(**base), {})["COUNT"]
    out["COUNT_STATE"] = verdicts(tbl(**{**base, "cnt": S}), {})["COUNT"]
    out["COUNT_MIXED"] = verdicts(tbl(**{**base, "cnt": Mx}), {})["COUNT"]
    fl = {m: True for m in MODELS}
    out["SA3_FLIP"] = verdicts(tbl(**base), fl)["SA3"]
    out["SA3_STATE_BOTH"] = verdicts(tbl(**{**base, "sa3k": S}), fl)["SA3"]
    out["SA3_ATT_BOTH"] = verdicts(tbl(**{**base, "sa3a": A}), fl)["SA3"]
    out["SA3_KEY_ATT_AGG_OTHER"] = verdicts(tbl(**{**base, "sa3a": Rd}), fl)["SA3"]
    out["SA3_MIXED"] = verdicts(tbl(**{**base, "sa3k": Mx}), fl)["SA3"]
    out["PASSAGE_PROPERTIES"] = verdicts(tbl(**base), {})["PASSAGE"]
    out["LANGUAGE_ONLY"] = verdicts(tbl(**{**base, "topic": A}), {})["PASSAGE"]
    p = tbl(**base); p.update({(MODELS[3], "topic"): "UNSTABLE", (MODELS[4], "topic"): "UNSTABLE"})
    out["PASSAGE_OPEN"] = verdicts(p, {})["PASSAGE"]
    p = tbl(**base); p.update({(m, "topic"): S for m in MODELS[:2]}); p.update({(m, "topic"): S for m in QWEN[:1]}); p.update({(m, "topic"): N for m in QWEN[1:]})
    out["TOPIC_UNDERPOWERED"] = verdicts(p, {})["TOPIC"]
    out["LANG_CONTROL_FAILED"] = verdicts(tbl(**{**base, "lang": Mx}), {})["CONTROL"]
    want = {"SCRIPT_STATE", "SCRIPT_NOT_STATE", "UNDERPOWERED", "SCRIPT_OPEN", "CASE_STATE", "CASE_NOT_STATE", "COUNT_NOT_STATE", "COUNT_STATE", "COUNT_MIXED", "SA3_FLIP", "SA3_STATE_BOTH", "SA3_ATT_BOTH",
            "SA3_KEY_ATT_AGG_OTHER", "SA3_MIXED", "PASSAGE_PROPERTIES", "LANGUAGE_ONLY", "PASSAGE_OPEN", "LANG_CONTROL_FAILED"}
    for k, v in out.items():
        assert k == v or k == "TOPIC_UNDERPOWERED" and v == "UNDERPOWERED", (k, v)
    assert want <= set(out) | {"UNDERPOWERED"}
    # label function: synthetic stats
    st = dict(E=3.0, E_alt=3.0, acc=1.0, c_S=0.9, c_kv=0.05, cp_S=0.9, cp_kv=0.05, c_randn=0.1)
    assert label(st, "scr", "q4_base") == "STATE"
    assert label({**st, "c_randn": 0.6}, "scr", "q4_base") == "STATE_UNSPECIFIC" and label({**st, "c_randn": 0.6}, "lang", "q4_base") == "STATE" and label({**st, "c_randn": 0.6}, "scr", "olmo_base") == "STATE"
    assert label({**st, "c_S": 0.05, "c_kv": 0.9}, "cnt", "q4_base") == "ATT" and label({**st, "c_S": 0.1, "c_kv": 0.1}, "cnt", "q4_base") == "REDUNDANT"
    assert label({**st, "c_S": 0.45, "c_kv": 0.45}, "cnt", "q4_base") == "MIXED" and label({**st, "E": 0.5}, "cnt", "q4_base") == "NOT_TESTABLE" and label({**st, "acc": 0.7}, "cnt", "q4_base") == "NOT_TESTABLE"
    print("selfcheck ok:", json.dumps(sorted(out)))


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selfcheck":
        selfcheck()
    elif mode == "pilot":
        run_pilot(sys.argv[2], sys.argv[3:])
    elif mode == "score":
        run_score(sys.argv[2], sys.argv[3:])
    else:
        raise SystemExit("modes: pilot | score | selfcheck")
