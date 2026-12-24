"""pub43 ZP3 analysis (cpu).  Registration: [record ZP3, not released].   Seeds: bootstrap 43398 (d1) / 43399 (d2), robustness seeds 43350-43379.
usage:
  python experiments/open_weight/repetition_test/analyze.py pilot OUTDIR TAG [TAG ...]   -> OUTDIR/pilot_<tag>.txt : unscored screen (host-row expression gate for every cell; small full run)
  python experiments/open_weight/repetition_test/analyze.py kc OUTDIR TAG [TAG ...]      -> OUTDIR/kc_summary.json / .txt : key-cosine summary and the (advisory) premise check of the error-driven-writes account
  python experiments/open_weight/repetition_test/analyze.py score OUTDIR TAG [TAG ...]   -> OUTDIR/an_scored.json / .txt : cells, contrasts, labels, account labels, verdict, resample and seed flip rates
Units (s, j) = (source, query).  M = lm_a - lm_b = first-token log mass of the target city of the host rendition minus that of the alternative rendition's city.  2 x 2 rows of one unit:
(state a, attention a) = A.host = Ah;  (state b, attention a) = A.sub = As;  (state a, attention b) = B.sub = Bs;  (state b, attention b) = B.host = Bh.  E_alt = mean(Ah - Bh).
PRIMARY state share (removal)  s = mean(Ah - As) / E_alt;  insertion s_ins = mean(Bs - Bh) / E_alt;  attention share a_rem = mean(Ah - Bs) / E_alt (= 1 - s_ins), a_ins = mean(As - Bh) / E_alt (= 1 - s);
interaction = s - s_ins.  Controls (E_alt units): c_same, c_twin, c_rand (Frobenius-matched), c_randm (read-matched).  Registered cell gates: testable iff E_alt >= 1 nat and paired accuracy >= 0.75;
control-clean iff max(c_randm, 0) <= max(s, 0) / 2.  ZO3-convention closures with E = mean(Ah - A.both) are reported (c_S, c_kv, y) for comparison with ZO3, not deciding.
Bootstrap: sources and queries resampled INDEPENDENTLY (uncoupled), the SAME resample for every cell of a (model, draw) so that contrasts are paired; 2,000 resamples; 95 % percentile CIs; a resample
with E_alt <= 0.25 in a cell is dropped from that cell's share CIs."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from experiments.open_weight.repetition_test import prompts as D

SEED_MAIN = 43398
SEEDS_ROB = list(range(43350, 43380))
NB = 2000
E_MIN, PACC_MIN = 1.0, 0.75
MARGIN = 0.10                                   # share margin of every contrast label (>= 5 x the draw-to-draw noise of s in ZO3 fact cells, 0.02)
CELLS = list(D.CELLS)
CONTRASTS = {   # name: (hi cell, lo cell, role)   delta = s(hi) - s(lo)
    "REP": ("k8_abs_P", "k1_eq", "precondition"), "LOW": ("k8_low_P", "k8_eq_P", "decides"), "U8": ("k8_abs_P", "k8_low_P", "decides"), "ERR": ("k8_abs_P", "k8_abs_I", "decides"),
    "UNI1": ("k1_abs", "k1_eq", "reported"), "REP_A": ("k8_abs_P", "k1_abs", "reported"), "REP_E": ("k8_eq_P", "k1_eq", "reported"), "CMP": ("k8_abs_P", "k8_eq_P", "reported"),
    "ERR_low": ("k8_low_P", "k8_low_I", "reported"), "ERR_eq": ("k8_eq_P", "k8_eq_I", "reported")}
DECIDING = ["REP", "LOW", "U8", "ERR"]
FACTOR = {"LOW": "freq", "U8": "presence", "ERR": "wording"}


def arrays(units, ns, nq):
    out = {}
    for u in units:
        s, j = u["s"], u["j"]
        for tag in ("A", "B", "M"):
            if tag not in u:
                continue
            pre = "B." if tag == "B" else "A."
            for nm, rec in u[tag].items():
                out.setdefault(pre + nm, np.full((ns, nq), np.nan))[s, j] = rec[0] - rec[1]
                if len(rec) > 4:
                    lc = np.array(rec[4], float)
                    mx = lc.max()
                    out.setdefault("dc" + pre + nm, np.full((ns, nq), np.nan))[s, j] = rec[0] - (mx + np.log(np.exp(lc - mx).sum()))
                out.setdefault("am" + pre + nm, np.full((ns, nq), np.nan))[s, j] = rec[2]
    return out


def boot_idx(ns, nq, seed, nb=NB):
    rng = np.random.default_rng(seed)
    return rng.integers(ns, size=(nb, ns)), rng.integers(nq, size=(nb, nq))


def bmean(X, si, qi):
    return X[si[:, :, None], qi[:, None, :]].mean((1, 2))


def ci(b):
    b = np.asarray(b, float)
    b = b[~np.isnan(b)]
    if len(b) < 100:
        return (float("nan"), float("nan"))
    return (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def ratio(num, den, ok=True):
    return float(num / den) if abs(den) > 1e-9 else float("nan")


def cell_point(arr):
    Ah, As, Akv, Ab, Asm, Atw, Ar = (arr["A." + r] for r in ("host", "sub", "kv", "both", "same", "twin", "rand"))
    Arm = arr["A.randm"]
    Bh, Bs, Bkv = arr["B.host"], arr["B.sub"], arr["B.kv"]
    Ea = float(np.nanmean(Ah - Bh))
    c = dict(E_alt=Ea, pacc=float(np.nanmean(Ah > Bh)))
    c["s"] = ratio(np.nanmean(Ah - As), Ea)
    c["s_ins"] = ratio(np.nanmean(Bs - Bh), Ea)
    c["a_rem"] = ratio(np.nanmean(Ah - Bs), Ea)
    c["a_ins"] = ratio(np.nanmean(As - Bh), Ea)
    c["interaction"] = c["s"] - c["s_ins"]
    c["s_bar"] = 0.5 * (c["s"] + c["s_ins"])
    for nm, X in (("same", Asm), ("twin", Atw), ("rand", Ar), ("randm", Arm)):
        c["c_" + nm] = ratio(np.nanmean(Ah - X), Ea)
    c["c_kvrow"] = ratio(np.nanmean(Ah - Akv), Ea)
    c["u_state_only"] = float(np.nanmean(Akv - Bkv))                       # nats: A.kv - B.kv (attention masked, state intact), reported
    c["u_over_E"] = ratio(c["u_state_only"], Ea)
    E = float(np.nanmean(Ah - Ab))                                         # ZO3 normaliser
    c["E_zo3"] = E
    c["cS_zo3"], c["ckv_zo3"] = ratio(np.nanmean(Ah - As), E), ratio(np.nanmean(Ah - Akv), E)
    c["y_zo3"] = c["cS_zo3"] - c["ckv_zo3"]
    c["testable"] = bool(Ea >= E_MIN and c["pacc"] >= PACC_MIN)
    c["clean"] = bool(max(c["c_randm"], 0) <= max(c["s"], 0) / 2)
    c["twin_over_s"] = ratio(c["c_twin"], c["s"]) if c["s"] > 0.05 else float("nan")
    c["acc_a"] = float(np.nanmean(Ah > 0))
    if "dcA.host" in arr:
        c["comp_acc_host"] = float(np.nanmean(arr["dcA.host"] > 0))
        c["comp_acc_state_only"] = float(np.nanmean(arr["dcA.kv"] > 0))     # does the state alone rank the target city above the pooled competitor cities (reported)
        c["comp_margin_state_only"] = float(np.nanmean(arr["dcA.kv"]))
    return c


def boot_cell(arr, si, qi):
    Ah, As, Akv, Ab = arr["A.host"], arr["A.sub"], arr["A.kv"], arr["A.both"]
    Arm, Atw = arr["A.randm"], arr["A.twin"]
    Bh, Bs, Bkv = arr["B.host"], arr["B.sub"], arr["B.kv"]
    Ea = bmean(Ah - Bh, si, qi)
    pacc = bmean((Ah > Bh).astype(float), si, qi)
    with np.errstate(divide="ignore", invalid="ignore"):
        g = Ea > 0.25
        s = np.where(g, bmean(Ah - As, si, qi) / Ea, np.nan)
        sins = np.where(g, bmean(Bs - Bh, si, qi) / Ea, np.nan)
        rm = np.where(g, bmean(Ah - Arm, si, qi) / Ea, np.nan)
        tw = np.where(g, bmean(Ah - Atw, si, qi) / Ea, np.nan)
    u = bmean(Akv - Bkv, si, qi)
    return dict(Ea=Ea, pacc=pacc, s=s, s_ins=sins, rm=rm, tw=tw, u=u, test=(Ea >= E_MIN) & (pacc >= PACC_MIN), clean=(np.maximum(rm, 0) <= np.maximum(s, 0) / 2))


def label_point(hi, lo, bhi, blo):
    """point label of one contrast from point cells and paired bootstraps."""
    if not (hi["testable"] and lo["testable"]):
        return "NT", float("nan"), (float("nan"), float("nan"))
    d = hi["s"] - lo["s"]
    db = bhi["s"] - blo["s"]
    lo_, hi_ = ci(db)
    if d >= MARGIN and lo_ > 0 and hi["clean"]:
        return "P", d, (lo_, hi_)
    if hi_ < MARGIN:
        return "A", d, (lo_, hi_)
    return "U", d, (lo_, hi_)


def label_boot(bhi, blo):
    """per-resample label (the CI clause is dropped inside a resample; gates, margin and control clause are recomputed from the resample)."""
    d = bhi["s"] - blo["s"]
    t = bhi["test"] & blo["test"] & ~np.isnan(d)
    lab = np.where(~t, "NT", np.where((d >= MARGIN) & bhi["clean"], "P", np.where(d < MARGIN, "A", "U")))
    return lab


def account(L):
    """L: dict contrast -> P / A / U / NT.  -> account label."""
    if L["REP"] != "P":
        return "NO_RISE" if L["REP"] == "A" else "REP_" + L["REP"]
    if any(L[c] not in ("P", "A") for c in ("LOW", "U8", "ERR")):
        return "UNRESOLVED"
    pres = [FACTOR[c] for c in ("LOW", "U8", "ERR") if L[c] == "P"]
    return "+".join(pres) if pres else "DOSE_ONLY"


def xverdict(ac):
    """cross-model verdict from {model: account}: GENERAL:<account> (all models give the same resolved account, >= 2 models), MODEL_DEPENDENT (all resolved, not all equal), PARTIAL (some resolved), NO_ACCOUNT."""
    gd = {t: a for t, a in ac.items() if a not in ("UNRESOLVED", "NO_RISE") and not a.startswith("REP_")}
    if len(gd) == len(ac) and len(ac) >= 2 and len(set(gd.values())) == 1:
        return "GENERAL:" + list(gd.values())[0]
    if len(gd) == len(ac) and len(ac) >= 2:
        return "MODEL_DEPENDENT"
    return "PARTIAL" if gd else "NO_ACCOUNT"


def pair_label(a, b):
    if a is None or b is None:
        return "NT"
    if "NT" in (a, b):
        return "NT"
    return a if a == b else "UNSTABLE"


def load(outdir, tags):
    files = {}
    for tag in tags:
        f1, f2 = Path(outdir) / f"{tag}_d1.json", Path(outdir) / f"{tag}_d2.json"
        if f1.exists() and f2.exists():
            files[tag] = (json.load(open(f1)), json.load(open(f2)))
    return files


def group(Rd, seed):
    """one (model, draw): cells, bootstraps, contrast labels."""
    ks = {c: Rd["types"].get(c) for c in CELLS}
    if any(v is None for v in ks.values()):
        return None
    ns, nq = ks[CELLS[0]]["n_src"], ks[CELLS[0]]["n_q"]
    si, qi = boot_idx(ns, nq, seed)
    cells, boots = {}, {}
    for c in CELLS:
        arr = arrays(ks[c]["units"], ns, nq)
        cells[c], boots[c] = cell_point(arr), boot_cell(arr, si, qi)
    con = {}
    for nm, (h, l, role) in CONTRASTS.items():
        lab, d, cii = label_point(cells[h], cells[l], boots[h], boots[l])
        lb = label_boot(boots[h], boots[l])
        db = boots[h]["s"] - boots[l]["s"]
        con[nm] = dict(label=lab, delta=d if lab != "NT" else float(cells[h]["s"] - cells[l]["s"]), ci=cii, hi=h, lo=l, role=role, share_ge_margin=float(np.nanmean(db >= MARGIN)), lab_b=lb,
                       delta_ci_all=ci(db))
    L = {c: con[c]["label"] for c in DECIDING}
    acc = account(L)
    acc_b = np.array([account({c: con[c]["lab_b"][i] for c in DECIDING}) for i in range(NB)])
    return dict(cells=cells, boots=boots, con=con, account=acc, account_b=acc_b, ns=ns, nq=nq)


def score(outdir, tags):
    outdir = Path(outdir)
    files = load(outdir, tags)
    G = {t: [group(R1, SEED_MAIN), group(R2, SEED_MAIN + 1)] for t, (R1, R2) in files.items()}
    rep, js = [], {}

    def f(x):
        return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.2f}"
    rep.append("ZP3 graded middle.  s = state share (removal, symmetric 2x2, E_alt units).  Cell gate: E_alt >= 1 nat and paired accuracy >= 0.75.  Control-clean: c_randm <= s/2.  "
               f"Contrast labels: P (delta >= {MARGIN}, CI lower > 0, higher cell clean), A (CI upper < {MARGIN}), U, NT.")
    verdicts = {}
    for t, gl in G.items():
        for di, g in enumerate(gl):
            d = f"d{di + 1}"
            if g is None:
                continue
            for c in CELLS:
                p, b = g["cells"][c], g["boots"][c]
                rep.append(f"{t:5s} {d} {c:9s} Ea {f(p['E_alt'])} pacc {f(p['pacc'])} test {int(p['testable'])} | s {f(p['s'])} [{f(ci(b['s'])[0])},{f(ci(b['s'])[1])}] s_ins {f(p['s_ins'])} a_rem {f(p['a_rem'])} "
                           f"inter {f(p['interaction'])} | same {f(p['c_same'])} twin {f(p['c_twin'])} rand {f(p['c_rand'])} randm {f(p['c_randm'])} clean {int(p['clean'])} | u {f(p['u_state_only'])} "
                           f"| zo3: E {f(p['E_zo3'])} cS {f(p['cS_zo3'])} ckv {f(p['ckv_zo3'])} y {f(p['y_zo3'])} | comp_acc host {f(p.get('comp_acc_host'))} state-only {f(p.get('comp_acc_state_only'))}")
            for nm, c in g["con"].items():
                rep.append(f"   CONTRAST {t} {d} {nm:7s} ({c['hi']} - {c['lo']}; {c['role']}): delta {f(c['delta'])} [{f(c['ci'][0])},{f(c['ci'][1])}] -> {c['label']}   P(delta>=margin in resample) {c['share_ge_margin']:.2f}")
            rep.append(f"   ACCOUNT {t} {d}: {g['account']}   (resample shares: " + ", ".join(f"{a} {np.mean(g['account_b'] == a):.2f}" for a in sorted(set(g['account_b']))) + ")")
        # pair labels (both draws)
        if all(g is not None for g in gl):
            pl = {nm: pair_label(gl[0]["con"][nm]["label"], gl[1]["con"][nm]["label"]) for nm in CONTRASTS}
            # the account label of the pair is the account computed from the PAIR labels of the deciding contrasts
            accpair = account({c: (pl[c] if pl[c] in ("P", "A", "NT") else "U") for c in DECIDING})
            verdicts[t] = dict(pair=pl, account_pair=accpair, account_d1=gl[0]["account"], account_d2=gl[1]["account"])
            rep.append(f"PAIR {t}: " + " ".join(f"{nm} {pl[nm]}" for nm in CONTRASTS) + f" -> ACCOUNT (from pair labels) {accpair}  [draw accounts {gl[0]['account']} / {gl[1]['account']}]")
    # cross-model verdict
    accs = {t: v["account_pair"] for t, v in verdicts.items()}
    V = xverdict(accs)
    # robustness: resample distribution of the cross-model verdict (independent resamples per (model, draw); pair labels recomputed from per-resample labels)
    vb = []
    for b in range(NB):
        ac = {}
        for t, gl in G.items():
            pl = {}
            for c in DECIDING:
                x, y = gl[0]["con"][c]["lab_b"][b], gl[1]["con"][c]["lab_b"][b]
                pl[c] = pair_label(x, y)
                if pl[c] == "UNSTABLE":
                    pl[c] = "U"
            ac[t] = account(pl)
        vb.append(xverdict(ac))
    vb = np.array(vb)
    # robustness over bootstrap seeds (the CI clause depends on the seed)
    vs = []
    for sd in SEEDS_ROB:
        ac = {}
        for t, (R1, R2) in files.items():
            g1, g2 = group(R1, sd), group(R2, sd + 1)
            pl = {c: pair_label(g1["con"][c]["label"], g2["con"][c]["label"]) for c in DECIDING}
            ac[t] = account({c: (pl[c] if pl[c] in ("P", "A", "NT") else "U") for c in DECIDING})
        vs.append(xverdict(ac))
    rep.append(f"VERDICT {V}; per-model accounts {accs}; resample shares " + ", ".join(f"{a} {np.mean(vb == a):.3f}" for a in sorted(set(vb))) +
               f"; same verdict under 30 other bootstrap seeds: {np.mean([x == V for x in vs]):.2f}")
    js = dict(verdict=V, accounts=accs, pairs={t: v["pair"] for t, v in verdicts.items()}, resample_shares={a: float(np.mean(vb == a)) for a in sorted(set(vb))},
              seed_same_share=float(np.mean([x == V for x in vs])),
              cells={f"{t}|d{di + 1}|{c}": g["cells"][c] for t, gl in G.items() for di, g in enumerate(gl) if g is not None for c in CELLS},
              contrasts={f"{t}|d{di + 1}|{nm}": {k: v for k, v in c.items() if k != "lab_b"} for t, gl in G.items() for di, g in enumerate(gl) if g is not None for nm, c in g["con"].items()})
    json.dump(js, open(outdir / "an_scored.json", "w"), default=float)
    (outdir / "an_scored.txt").write_text("\n".join(rep))
    print("\n".join(rep))


def pilot(outdir, tags):
    outdir = Path(outdir)
    for tag in tags:
        p = outdir / f"{tag}_pilot.json"
        if not p.exists():
            continue
        R = json.load(open(p))
        rep = [f"PILOT {tag} model {R['model']} (unscored; host-row expression screen, 8 sources x 2 queries, D = 32; go criterion per cell: E_alt >= {E_MIN} and paired accuracy >= {PACC_MIN})"]
        for c in CELLS:
            kt = R["types"].get(c + ".host")
            if not kt:
                continue
            ns, nq = kt["n_src"], kt["n_q"]
            arr = arrays(kt["units"], ns, nq)
            ha, hb = arr["A.host"], arr["B.host"]
            ealt, pacc = float(np.nanmean(ha - hb)), float(np.nanmean(ha > hb))
            rep.append(f"{c:9s} E_alt {ealt:6.2f} pacc {pacc:.2f} M_a {np.nanmean(ha):7.2f} M_b {np.nanmean(hb):7.2f} {'GO' if ealt >= E_MIN and pacc >= PACC_MIN else 'no-go'}  tokens {np.mean(kt['enc']['n_tok_a']):.0f}")
        rep.append("small full run (4 sources x 2 queries; pilot values, not scored)")
        for c in CELLS:
            kt = R["types"].get(c + ".full")
            if not kt:
                continue
            ns, nq = kt["n_src"], kt["n_q"]
            pt = cell_point(arrays(kt["units"], ns, nq))
            rep.append(f"{c:9s} E_alt {pt['E_alt']:.2f} pacc {pt['pacc']:.2f} s {pt['s']:.2f} s_ins {pt['s_ins']:.2f} a_rem {pt['a_rem']:.2f} same {pt['c_same']:.2f} twin {pt['c_twin']:.2f} rand {pt['c_rand']:.2f} "
                       f"randm {pt['c_randm']:.2f} u {pt['u_state_only']:.2f} comp_acc_state_only {pt.get('comp_acc_state_only', float('nan')):.2f} (pilot values; not scored)")
        txt = "\n".join(rep)
        (outdir / f"pilot_{tag}.txt").write_text(txt)
        print(txt)


def kc(outdir, tags):
    outdir = Path(outdir)
    rep, js = ["ZP3 key-cosine measurement (unscored; pilot-split sources; keys L2-normalised in the delta-rule kernel; cosine of the keys written at the first token of the city word of repeated statements; mean over heads, pairs and linear layers)"], {}
    for tag in tags:
        p = outdir / f"{tag}_kc.json"
        if not p.exists():
            continue
        R = json.load(open(p))["kc"]
        summ = {}
        for cell, rows in R.items():
            lay = sorted({int(l) for r in rows for l in r["layers"]})
            sm = {}
            for key in ("TT", "C0C0", "C1C1", "C2C2", "TC0", "TC1", "TC2", "TN"):
                v = [np.mean([r["layers"][str(l)][key] for r in rows if key in r["layers"][str(l)]]) for l in lay if any(key in r["layers"][str(l)] for r in rows)]
                if v:
                    sm[key] = float(np.mean(v))
                    sm[key + "_first_last_layer"] = [float(np.mean([r["layers"][str(lay[0])][key] for r in rows if key in r["layers"][str(lay[0])]])),
                                                     float(np.mean([r["layers"][str(lay[-1])][key] for r in rows if key in r["layers"][str(lay[-1])]]))]
            summ[cell] = sm
        pI, pP = summ.get("k8_abs_I", {}).get("TT"), summ.get("k8_abs_P", {}).get("TT")
        gap = None if pI is None or pP is None else pI - pP
        summ["premise"] = dict(kc_I=pI, kc_P=pP, gap=gap, passes=None if gap is None else bool(gap >= 0.15))
        js[tag] = summ
        for cell in CELLS:
            if cell in summ:
                rep.append(f"{tag:5s} {cell:9s} " + " ".join(f"{k} {v:.3f}" for k, v in summ[cell].items() if not k.endswith('layer')))
        rep.append(f"{tag:5s} PREMISE (advisory): kc_I {pI} kc_P {pP} gap {gap} (>= 0.15 -> premise of error-driven writes satisfied: {summ['premise']['passes']})")
    (outdir / "kc_summary.json").write_text(json.dumps(js, default=float))
    (outdir / "kc_summary.txt").write_text("\n".join(rep))
    print("\n".join(rep))


if __name__ == "__main__":
    {"pilot": pilot, "kc": kc, "score": score}[sys.argv[1]](sys.argv[2], sys.argv[3:])
