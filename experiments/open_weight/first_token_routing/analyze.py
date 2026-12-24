"""pub42 ZO1 analysis (cpu).  Registration: [record ZO1, not released].   Seeds: main bootstrap 42198 (draw 2: 42199), 30 robustness seeds 42300-42329.
usage:
  python experiments/open_weight/first_token_routing/analyze.py pilot  PILOT.json TAG OUTDIR     -> OUTDIR/variants_TAG.json (variant per type by the registered pilot rule) + OUTDIR/pilot_TAG.txt
  python experiments/open_weight/first_token_routing/analyze.py score  OUTDIR TAG [TAG ...]      -> OUTDIR/an_scored.json / .txt   (cells, type table, per-model contrasts, verdict, robustness, edge types)
  python experiments/open_weight/first_token_routing/analyze.py selfcheck                        -> synthetic-data test of the verdict machinery (every registered outcome reachable, the right string under H-copy / H-spread / ...)
Cell = (model tag, type, draw).  Units (s, j) = (source, query).  M = lm_a - lm_b.  Removal direction = batch A (host = Xa), insertion = batch B (host = Xb).
Closures are ratios of means over units (ZL4's convention): E = mean(M_host - M_both); c_S = mean(M_host - M_sub) / E; c_kv = mean(M_host - M_kv) / E; y = c_kv - c_S."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from experiments.open_weight.first_token_routing import prompts as D

SEED_MAIN = 42198
SEEDS_ROB = list(range(42300, 42330))
NB = 2000
BARS = dict(E=2.0, lr=0.7, acc=0.6)               # testability: E >= 2 nats, host-Xa generated-label rate >= 0.7, mean first-token accuracy of the two hosts >= 0.6
ACC_STRICT = 0.95                                 # reported, not required
QUADS = [("copy", "local"), ("copy", "spread"), ("noncopy", "local"), ("noncopy", "spread")]
CORE_Q = {t: D.QUAD[t] for t in D.CORE}
ROWS_A = ["host", "sub", "kv", "both", "same", "rand", "randn"]
ROWS_B = ["host", "sub", "kv", "both"]
# registered rule constants
BAR_EFFECT, BAR_CI, BAR_SMALL = 0.5, 0.3, 0.2
MIN_MODELS = 4
MD_Y, MD_MODELS = 0.3, 2


def arrays(units, Dn, ns, nq):
    out = {}
    for u in units:
        if u["D"] != Dn:
            continue
        s, j = u["s"], u["j"]
        for tag in ("A", "B", "M"):
            if tag not in u:
                continue
            for nm, rec in u[tag].items():
                pre = "B." if tag == "B" else "A."
                out.setdefault(pre + nm, np.full((ns, nq), np.nan))[s, j] = rec[0] - rec[1]
                out.setdefault("L" + pre + nm, np.full((ns, nq), np.nan))[s, j] = rec[3]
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


def cell_stats(units, Dn, ns, nq, si, qi):
    """point + bootstrap quantities of one (type, draw) cell."""
    arr = arrays(units, Dn, ns, nq)
    h, bo = arr["A.host"], arr["A.both"]
    pt, bt = {}, {}
    E = float(np.nanmean(h - bo))
    Eb = bmean(h - bo, si, qi)
    pt["E"], bt["E"] = E, Eb
    for r in ("sub", "kv", "same", "rand", "randn"):
        d = h - arr["A." + r]
        pt["c_" + r] = float(np.nanmean(d)) / E if abs(E) > 1e-9 else float("nan")
        with np.errstate(divide="ignore", invalid="ignore"):
            bt["c_" + r] = np.where(Eb > 0.25, bmean(d, si, qi) / Eb, np.nan)
    # insertion closure convention: total insertion effect = M(host Xa) - M(host Xb) is E_alt; ins_r = mean(M_r - M_Bhost) / E_alt
    ealt = float(np.nanmean(arr["A.host"]) - np.nanmean(arr["B.host"]))
    pt["E_alt"] = ealt
    for r in ("sub", "kv"):
        pt["ins_" + r] = float(np.nanmean(arr["B." + r] - arr["B.host"])) / ealt if abs(ealt) > 1e-9 else float("nan")
    accA, accB = bmean(arr["A.host"] > 0, si, qi), bmean(arr["B.host"] < 0, si, qi)
    bt["acc"] = 0.5 * (accA + accB)
    pt["acc"] = 0.5 * (float(np.nanmean(arr["A.host"] > 0)) + float(np.nanmean(arr["B.host"] < 0)))
    bt["lr"] = bmean((arr["LA.host"] == 1).astype(float), si, qi)
    pt["lr"] = float(np.nanmean(arr["LA.host"] == 1))
    pt["lr_b"] = float(np.nanmean(arr["LB.host"] == 2))
    with np.errstate(invalid="ignore"):
        bt["y"] = bt["c_kv"] - bt["c_sub"]
    pt["y"] = pt["c_kv"] - pt["c_sub"]
    return pt, bt


def testable(E, lr, acc):
    return (E >= BARS["E"]) & (lr >= BARS["lr"]) & (acc >= BARS["acc"])


def quad_means(types_y, types_ok):
    """types_y: {type: y (scalar or array)}, types_ok: {type: bool (scalar or array)} -> {quad: mean y over testable core types of the quadrant (nan if none)}."""
    out = {}
    for qd in QUADS:
        ts = [t for t in D.CORE if CORE_Q[t] == qd]
        ys = np.stack([np.asarray(types_y[t], float) for t in ts])
        ok = np.stack([np.asarray(types_ok[t], bool) for t in ts])
        ysel = np.where(ok & ~np.isnan(ys), ys, np.nan)
        with np.errstate(all="ignore"):
            n = (~np.isnan(ysel)).sum(0)
            out[qd] = np.where(n > 0, np.nansum(ysel, 0) / np.maximum(n, 1), np.nan)
    return out


def deltas(qm):
    cl, cs, nl, ns_ = qm[("copy", "local")], qm[("copy", "spread")], qm[("noncopy", "local")], qm[("noncopy", "spread")]
    d_copy = 0.5 * ((cl + cs) - (nl + ns_))
    d_spread = 0.5 * ((cs + ns_) - (cl + nl))
    return d_copy, d_spread


def draw_flags(dc, dcs_lo, ds, dss_lo_neg):
    """registered per-draw rule flags for one model.  dc, ds: point deltas; dcs_lo: lower CI of delta_copy; dss_lo_neg: lower CI of (-delta_spread)."""
    cp = (dc >= BAR_EFFECT) and (dcs_lo >= BAR_CI) and (abs(ds) <= BAR_SMALL)
    sp = (-ds >= BAR_EFFECT) and (dss_lo_neg >= BAR_CI) and (abs(dc) <= BAR_SMALL)
    bo = (dc >= BAR_EFFECT) and (dcs_lo >= BAR_CI) and (-ds >= BAR_EFFECT) and (dss_lo_neg >= BAR_CI)
    return dict(copy=bool(cp), spread=bool(sp), both=bool(bo))


def verdict(models):
    """models: {tag: dict(all4=bool, copy=bool, spread=bool, both=bool, mdet=bool)} (each already 'in both draws').  -> verdict string."""
    n4 = [t for t, m in models.items() if m["all4"]]
    if len(n4) < MIN_MODELS:
        return "UNDERPOWERED"
    nc = sum(models[t]["copy"] for t in n4)
    ns_ = sum(models[t]["spread"] for t in n4)
    nb = sum(models[t]["both"] for t in n4)
    if nc >= MIN_MODELS:
        return "COPY_DETERMINES"
    if ns_ >= MIN_MODELS:
        return "SPREAD_DETERMINES"
    if nb >= MIN_MODELS:
        return "BOTH_FACTORS"
    if sum(m["mdet"] for m in models.values()) >= MD_MODELS:
        return "MODEL_DETERMINED"
    return "MIXED"


def model_det(ytypes, oktypes):
    """every testable core type has the same sign of y with |y| >= 0.3 (needs >= 3 testable core types)."""
    ys = [ytypes[t] for t in D.CORE if oktypes[t] and not np.isnan(ytypes[t])]
    if len(ys) < 3:
        return False
    return bool(all(y >= MD_Y for y in ys) or all(y <= -MD_Y for y in ys))


def analyse(data, seed_main, dyn=True):
    """data: {tag: {draw: {type: dict(units, n_src, n_q)}}} -> result dict (point verdict ingredients with bootstrap CIs; dynamic resampling for flip rates)."""
    res = dict(models={}, cells={})
    nbt = {}
    for tag, dd in data.items():
        flags_draw = {}
        mdet_draw = {}
        all4_draw = {}
        for di, dr in enumerate(("d1", "d2")):
            cells, boots = {}, {}
            for typ in D.TYPES:
                if typ not in dd[dr]:
                    continue
                c = dd[dr][typ]
                si, qi = boot_idx(c["n_src"], c["n_q"], seed_main + di)
                dlist = sorted({u["D"] for u in c["units"]})
                Dn = 32 if 32 in dlist else dlist[-1]
                pt, bt = cell_stats(c["units"], Dn, c["n_src"], c["n_q"], si, qi)
                pt["testable"] = bool(testable(pt["E"], pt["lr"], pt["acc"]))
                pt["in_band"] = bool(pt["testable"] and pt["acc"] <= ACC_STRICT)
                cells[typ] = pt
                boots[typ] = bt
            y_pt = {t: cells[t]["y"] for t in D.CORE if t in cells}
            ok_pt = {t: cells[t]["testable"] for t in D.CORE if t in cells}
            if len(y_pt) < len(D.CORE):
                flags_draw[dr] = dict(copy=False, spread=False, both=False)
                mdet_draw[dr] = False
                all4_draw[dr] = False
                res["cells"][(tag, dr)] = cells
                continue
            qm = quad_means(y_pt, ok_pt)
            dc, ds = deltas(qm)
            # CI: type set fixed at the point-testable set, bootstrap of y
            y_b = {t: boots[t]["y"] for t in D.CORE}
            qmb = quad_means(y_b, {t: np.full(NB, ok_pt[t]) for t in D.CORE})
            dcb, dsb = deltas(qmb)
            a4 = bool(all(not np.isnan(qm[q]) for q in QUADS))
            fl = draw_flags(float(dc), ci(dcb)[0], float(ds), ci(-dsb)[0]) if a4 else dict(copy=False, spread=False, both=False)
            fl.update(dc=float(dc), ds=float(ds), dc_ci=ci(dcb), ds_ci=ci(dsb), qm={f"{a}/{b}": (None if np.isnan(v) else float(v)) for (a, b), v in qm.items()})
            flags_draw[dr] = fl
            mdet_draw[dr] = model_det(y_pt, ok_pt)
            all4_draw[dr] = a4
            res["cells"][(tag, dr)] = cells
            if dyn:                                                           # dynamic resampling: testability and y recomputed in every resample
                ok_b = {t: testable(boots[t]["E"], boots[t]["lr"], boots[t]["acc"]) & (boots[t]["E"] > 0.25) for t in D.CORE}
                qmd = quad_means(y_b, ok_b)
                dcd, dsd = deltas(qmd)
                nbt[(tag, dr)] = dict(dc=dcd, ds=dsd, all4=np.all([~np.isnan(qmd[q]) for q in QUADS], 0),
                                      mdet=np.array([model_det({t: y_b[t][k] for t in D.CORE}, {t: bool(ok_b[t][k]) for t in D.CORE}) for k in range(NB)]))
        res["models"][tag] = dict(
            all4=all(all4_draw.get(d, False) for d in ("d1", "d2")),
            copy=all(flags_draw[d]["copy"] for d in ("d1", "d2")), spread=all(flags_draw[d]["spread"] for d in ("d1", "d2")), both=all(flags_draw[d]["both"] for d in ("d1", "d2")),
            mdet=all(mdet_draw.get(d, False) for d in ("d1", "d2")), draws=flags_draw)
    res["verdict"] = verdict(res["models"])
    res["boot"] = nbt
    return res


def flip_rates(res, tags):
    """share of resamples (testability, y recomputed in every resample; point-version of the rules, i.e. without the CI clauses) in which the registered verdict string holds; and for the
    thresholded quantities: P(delta_copy >= 0.5), P(|delta_spread| <= 0.2), P(all four quadrants testable) per model and draw."""
    out = dict(per_model={})
    pv = []
    for k in range(NB):
        mods = {}
        for t in tags:
            fl = {}
            a4 = True
            for dr in ("d1", "d2"):
                b = res["boot"].get((t, dr))
                if b is None:
                    a4 = False
                    fl[dr] = dict(copy=False, spread=False, both=False)
                    continue
                dc, ds, ok4 = b["dc"][k], b["ds"][k], bool(b["all4"][k])
                a4 = a4 and ok4
                fl[dr] = draw_flags(dc, dc, ds, -ds) if ok4 else dict(copy=False, spread=False, both=False)
            mods[t] = dict(all4=a4, copy=fl["d1"]["copy"] and fl["d2"]["copy"], spread=fl["d1"]["spread"] and fl["d2"]["spread"], both=fl["d1"]["both"] and fl["d2"]["both"],
                           mdet=all(bool(res["boot"][(t, dr)]["mdet"][k]) for dr in ("d1", "d2") if (t, dr) in res["boot"]) if all((t, dr) in res["boot"] for dr in ("d1", "d2")) else False)
        pv.append(verdict(mods))
    cnt = {}
    for v in pv:
        cnt[v] = cnt.get(v, 0) + 1
    out["verdict_shares_point_rules"] = {k: v / NB for k, v in sorted(cnt.items())}
    for t in tags:
        for dr in ("d1", "d2"):
            b = res["boot"].get((t, dr))
            if b is None:
                continue
            with np.errstate(invalid="ignore"):
                out["per_model"][f"{t}.{dr}"] = dict(P_all4=float(np.mean(b["all4"])), P_dcopy_ge_0p5=float(np.nanmean(np.where(b["all4"], b["dc"] >= BAR_EFFECT, np.nan))),
                                                     P_abs_dspread_le_0p2=float(np.nanmean(np.where(b["all4"], np.abs(b["ds"]) <= BAR_SMALL, np.nan))),
                                                     P_dspread_le_m0p5=float(np.nanmean(np.where(b["all4"], b["ds"] <= -BAR_EFFECT, np.nan))))
    return out


# ------------------------------------------------------------------------------------------------------------------ loading
def load(outdir, tag):
    data = {}
    for dr in ("d1", "d2"):
        R = json.load(open(Path(outdir) / f"{tag}_{dr}.json"))
        data[dr] = {}
        for key, kt in R["types"].items():
            data[dr][kt["typ"]] = dict(units=kt["units"], n_src=kt["n_src"], n_q=kt["n_q"], v=kt["v"])
    return data


# ------------------------------------------------------------------------------------------------------------------ pilot
def pilot(path, tag, outdir):
    R = json.load(open(path))
    rep, var = [f"PILOT {tag} model {R['model']}: unscored; the variant per type is chosen by the registered rule (lowest variant that is testable at D = 32 on the pilot rows; v0 if none)"], {}
    for typ in D.TYPES:
        cand = {}
        for v in range(D.NV[typ]):
            k = f"{typ}.v{v}"
            if k not in R["types"]:
                continue
            kt = R["types"][k]
            ns, nq = kt["n_src"], kt["n_q"]
            si, qi = boot_idx(ns, nq, SEED_MAIN)
            pt, bt = cell_stats(kt["units"], 32, ns, nq, si, qi)
            pt["testable"] = bool(testable(pt["E"], pt["lr"], pt["acc"]))
            cand[v] = pt
            rep.append(f"{typ:9s} v{v} E {pt['E']:6.2f} lr {pt['lr']:.2f} acc {pt['acc']:.2f} testable {pt['testable']!s:5s} c_S {pt['c_sub']:.2f} c_kv {pt['c_kv']:.2f} c_same {pt['c_same']:.2f} "
                       f"c_rand {pt['c_rand']:.2f} c_randn {pt['c_randn']:.2f} (pilot values, 12 units, not scored)")
        if cand:
            ok = [v for v in sorted(cand) if cand[v]["testable"]]
            var[typ] = ok[0] if ok else 0
            rep.append(f"{typ:9s} -> variant {var[typ]}" + ("" if ok else "  (no variant testable on the pilot rows; v0 is scored and will be NOT_TESTABLE if it stays so)"))
    # quadrant summary
    for qd in QUADS:
        ts = [t for t in D.CORE if CORE_Q[t] == qd and t in var]
        n = sum(1 for t in ts if any(f"{t}.v{v}" in R["types"] and testable_pilot(R, t, v) for v in range(D.NV[t]) if v == var[t]))
        rep.append(f"quadrant {qd}: {n} of {len(ts)} types testable on the pilot rows with the chosen variant")
    Path(outdir).mkdir(parents=True, exist_ok=True)
    json.dump(var, open(Path(outdir) / f"variants_{tag}.json", "w"))
    txt = "\n".join(rep)
    (Path(outdir) / f"pilot_{tag}.txt").write_text(txt)
    print(txt)


def testable_pilot(R, typ, v):
    kt = R["types"][f"{typ}.v{v}"]
    si, qi = boot_idx(kt["n_src"], kt["n_q"], SEED_MAIN)
    pt, _ = cell_stats(kt["units"], 32, kt["n_src"], kt["n_q"], si, qi)
    return bool(testable(pt["E"], pt["lr"], pt["acc"]))


# ------------------------------------------------------------------------------------------------------------------ scored analysis
def fmt(x, d=2):
    return "nan" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{d}f}"


def score(outdir, tags):
    data = {t: load(outdir, t) for t in tags}
    res = analyse(data, SEED_MAIN)
    flips = flip_rates(res, tags)
    rob = []
    for sd in SEEDS_ROB:
        r2 = analyse(data, sd, dyn=False)
        rob.append(r2["verdict"])
    rob_share = {v: rob.count(v) / len(rob) for v in sorted(set(rob))}
    lines = [f"ZO1 registered analysis.  Models {tags}.  VERDICT (registered, main seed {SEED_MAIN}): {res['verdict']}",
             f"robustness: verdict string under 30 other bootstrap seeds {rob_share}; under unit resampling with the point version of the rules {flips['verdict_shares_point_rules']}", ""]
    for t in tags:
        m = res["models"][t]
        lines.append(f"MODEL {t}: all four quadrants testable in both draws: {m['all4']}  copy {m['copy']} spread {m['spread']} both {m['both']} model_determined {m['mdet']}")
        for dr in ("d1", "d2"):
            f = m["draws"].get(dr, {})
            if "dc" in f:
                lines.append(f"   {dr}: delta_copy {f['dc']:.2f} CI [{f['dc_ci'][0]:.2f}, {f['dc_ci'][1]:.2f}]  delta_spread {f['ds']:.2f} CI [{f['ds_ci'][0]:.2f}, {f['ds_ci'][1]:.2f}]  quadrant y {f['qm']}  flags copy {f['copy']} spread {f['spread']} both {f['both']}")
            fr = flips["per_model"].get(f"{t}.{dr}")
            if fr:
                lines.append(f"        resampling: P(all4) {fr['P_all4']:.2f} P(dcopy>=0.5) {fr['P_dcopy_ge_0p5']:.2f} P(|dspread|<=0.2) {fr['P_abs_dspread_le_0p2']:.2f} P(dspread<=-0.5) {fr['P_dspread_le_m0p5']:.2f}")
    lines.append("")
    lines.append("CELLS (pooled over nothing: per draw)  type | model | draw | quadrant | E | label rate | acc | testable | c_S | c_kv | y | c_same | c_rand | c_randn | ins_S | ins_kv")
    for t in tags:
        for dr in ("d1", "d2"):
            for typ in D.TYPES:
                c = res["cells"].get((t, dr), {}).get(typ)
                if c is None:
                    continue
                q = "/".join(D.QUAD[typ]) if typ in D.QUAD else "edge"
                lines.append(f"{typ:9s} {t:11s} {dr} {q:16s} E {c['E']:6.2f} lr {c['lr']:.2f} acc {c['acc']:.2f} testable {c['testable']!s:5s} c_S {c['c_sub']:5.2f} c_kv {c['c_kv']:5.2f} y {c['y']:5.2f} "
                             f"same {c['c_same']:5.2f} rand {c['c_rand']:5.2f} randn {c['c_randn']:5.2f} ins_S {c['ins_sub']:5.2f} ins_kv {c['ins_kv']:5.2f}")
    txt = "\n".join(lines)
    Path(outdir).mkdir(parents=True, exist_ok=True)
    (Path(outdir) / "an_scored.txt").write_text(txt)
    out = dict(verdict=res["verdict"], robustness_seeds=rob_share, flips=flips, models={t: {k: v for k, v in res["models"][t].items()} for t in tags},
               cells={f"{t}.{dr}": res["cells"].get((t, dr), {}) for t in tags for dr in ("d1", "d2")})
    (Path(outdir) / "an_scored.json").write_text(json.dumps(out, indent=1, default=lambda o: None if isinstance(o, float) and np.isnan(o) else str(o)))
    print(txt)


# ------------------------------------------------------------------------------------------------------------------ synthetic self-check
def synth(tag_effect, rng, ns=24, nq=4, noise=0.25):
    """tag_effect: {type: (c_S, c_kv, E)} -> fake {draw: {type: cell}} with per-unit rows generated so that the closures equal the given values in expectation."""
    out = {}
    for dr in ("d1", "d2"):
        out[dr] = {}
        for typ in D.TYPES:
            cS, ck, E = tag_effect.get(typ, (0.5, 0.5, 5.0))
            units = []
            for s in range(ns):
                for j in range(nq):
                    e = E * (1 + noise * rng.normal())
                    host, both = e / 2, -e / 2
                    A = {"host": host, "sub": host - cS * e, "kv": host - ck * e, "both": both, "same": host - 0.03 * e, "rand": host - 0.05 * e, "randn": host - 0.05 * e}
                    B = {"host": -host, "sub": -host + cS * e, "kv": -host + ck * e, "both": host}
                    u = dict(typ=typ, s=s, j=j, D=32)
                    u["A"] = {k: [v + 0.1 * rng.normal(), 0.0, 0, 1 if k == "host" else 0] for k, v in A.items()}
                    u["B"] = {k: [v + 0.1 * rng.normal(), 0.0, 0, 2 if k == "host" else 0] for k, v in B.items()}
                    u["M"] = {"randn": u["A"]["randn"]}
                    units.append(u)
            out[dr][typ] = dict(units=units, n_src=ns, n_q=nq, v=0)
    return out


def selfcheck():
    rng = np.random.default_rng(0)
    ATT, STA = (0.05, 0.9, 6.0), (0.9, 0.05, 6.0)
    def eff(rule):
        e = {}
        for t in D.CORE:
            cp, sp = D.QUAD[t]
            if rule == "copy":
                e[t] = ATT if cp == "copy" else STA
            elif rule == "spread":
                e[t] = ATT if sp == "local" else STA
            elif rule == "both":
                e[t] = (0.05, 0.95, 6.0) if (cp == "copy" and sp == "local") else ((0.95, 0.05, 6.0) if (cp == "noncopy" and sp == "spread") else (0.45, 0.45, 6.0))
            elif rule == "model":
                e[t] = ATT
            elif rule == "mixed":
                e[t] = (0.45, 0.45, 6.0)
        return e
    def run(rules, E_override=None):
        data = {}
        for i, r in enumerate(rules):
            e = eff(r)
            if E_override and i in E_override:
                for t in E_override[i]:
                    e[t] = (e[t][0], e[t][1], 0.5)             # not testable (E < 2)
            data[f"m{i}"] = synth(e, rng)
        return analyse(data, SEED_MAIN)["verdict"]
    cases = {"COPY_DETERMINES": run(["copy"] * 5), "SPREAD_DETERMINES": run(["spread"] * 5), "BOTH_FACTORS": run(["both"] * 5), "MODEL_DETERMINED": run(["model"] * 5), "MIXED": run(["mixed"] * 5),
             "UNDERPOWERED": run(["copy"] * 5, {i: ["sent_L", "lang_L"] for i in range(3)})}
    ok = True
    for k, v in cases.items():
        print(f"synthetic {k:18s} -> {v}  {'OK' if k == v else 'MISMATCH'}")
        ok &= (k == v)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "pilot":
        pilot(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "score":
        score(sys.argv[2], sys.argv[3:])
    elif cmd == "selfcheck":
        selfcheck()
