"""pub43 ZP5 analysis (CPU).  Registration: [record ZP5, not released].   Bootstrap seeds 43598 (d1) / 43599 (d2).
usage:
  python experiments/open_weight/reply_token_test/analyze.py pilot OUTDIR TAG [TAG ...]    -> OUTDIR/pilot_<tag>.txt + OUTDIR/variants_<tag>.json (variant rule: lowest variant testable at k = 16, else v0; uses E and paired accuracy only)
  python experiments/open_weight/reply_token_test/analyze.py score OUTDIR TAG [TAG ...]    -> OUTDIR/an_scored.json / .txt : cells, labels, pair labels, T1 / T2 / T3, resample flip rates
  python experiments/open_weight/reply_token_test/analyze.py selfcheck                     -> synthetic worlds: every registered outcome string is reachable
Units (s, j) = (source, cue).  M = lm_a - lm_b at the read token.  REPLY closures (k > 0): E = mean(M_host - M_bothR); c_S = mean(M_host - M_subR) / E; c_kv = mean(M_host - M_kvR) / E; y = c_S - c_kv;
  E_alt = mean(M_host - M_hostB) (hostB = the run with the donor reply); paired accuracy = share of units with M_host > M_hostB; insertion ins_r = mean(M_B,r - M_hostB) / mean(M_bothB - M_hostB).
  Controls: c_rand = scale-1 Frobenius-matched random row (rg1); c_randm = per unit the random row (of rg0..rg3) whose read-position activity dl is closest (in log) to that of subR (read-matched; chosen by dl only, never by M).
SOURCE closures (v0 types, descriptive): the same with subS / kvS / bothS / rs0..rs3.
Cell label (registered): testable iff E >= 1 nat and paired accuracy >= 0.75; STATE iff testable, y >= 0.3, c_S >= 0.4 and max(|c_rand|, |c_randm|) <= c_S / 2 (language: the control clause is not required);
  STATE_NS iff the same without the control clause satisfied; ATTN iff y <= -0.3 and c_kv >= 0.4; NEITHER otherwise; NOT_TESTABLE iff not testable.  Pair label = the label if both draws agree, NOT_TESTABLE if either is, else UNSTABLE.
Bootstrap (as coded): value-sharing source PAIRS (ns / 2 clusters, both members kept) and cues resampled with replacement independently, 2,000 resamples; the same index arrays are reused for every cell of a draw with
the same (n_src, n_q) (coupled across cells and models, independent across the two draws); a resample whose E <= 0.25 gives NaN closures (label NOT_TESTABLE there, since the gate E >= 1 fails)."""
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from experiments.open_weight.reply_token_test import prompts as D

SEEDS = {"d1": 43598, "d2": 43599}
NB = 2000
E_MIN, PACC_MIN = 1.0, 0.75
Y_MIN, WIN_MIN = 0.3, 0.4
MODELS = ["q4_chat", "olmo_sft"]
KP = 16                                                   # primary k
SC = [0.5, 1.0, 2.0, 4.0]


# ------------------------------------------------------------------------------------------------------------------------------ arrays
def arrays(cell):
    ns, nq = cell["n_src"], cell["n_q"]
    out = {}
    for u in cell["units"]:
        s, j = u["s"], u["j"]
        for tag in ("A", "B"):
            for nm, rec in u[tag].items():
                out.setdefault(f"{tag}.{nm}", np.full((ns, nq), np.nan))[s, j] = rec[0] - rec[1]
                out.setdefault(f"d{tag}.{nm}", np.full((ns, nq), np.nan))[s, j] = rec[2]
                out.setdefault(f"m{tag}.{nm}", np.full((ns, nq), np.nan))[s, j] = float(np.exp(rec[0]) + np.exp(rec[1]))
    return out


def boot_idx(ns, nq, seed, nb=NB):
    rng = np.random.default_rng(seed)
    npair = ns // 2
    pi = rng.integers(npair, size=(nb, npair))
    si = np.stack([2 * pi, 2 * pi + 1], 2).reshape(nb, ns)
    return si, rng.integers(nq, size=(nb, nq))


def bmean(X, si, qi):
    return X[si[:, :, None], qi[:, None, :]].mean((1, 2))


def ci(b):
    b = b[~np.isnan(b)]
    return (float("nan"), float("nan")) if len(b) < 100 else (float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))


def pick_matched(arr, sub, grid, ref):
    """read-matched random row: per unit the grid row whose dl is closest in log to dl[ref]; returns M of that row [ns, nq] and the activity ratio dl_pick / dl_ref."""
    names = [f"{grid}{i}" for i in range(4)]
    dl = np.stack([arr["dA." + n] for n in names], 0)
    dref = arr["dA." + ref]
    idx = np.argmin(np.abs(np.log(np.maximum(dl, 1e-6)) - np.log(np.maximum(dref, 1e-6))[None]), 0)
    Ms = np.stack([arr["A." + n] for n in names], 0)
    M = np.take_along_axis(Ms, idx[None], 0)[0]
    ratio = np.take_along_axis(dl, idx[None], 0)[0] / np.maximum(dref, 1e-6)
    return M, ratio, idx


# ------------------------------------------------------------------------------------------------------------------------------ cell quantities
def quantities(arr, fam, k, si=None, qi=None):
    """fam = 'R' (reply closures) or 'S' (source closures).  si / qi None: point estimates (scalars); else bootstrap arrays [nb]."""
    f = (lambda X: float(np.nanmean(X))) if si is None else (lambda X: bmean(X, si, qi))
    sub, kv, both, grid = ("subR", "kvR", "bothR", "rg") if fam == "R" else ("subS", "kvS", "bothS", "rs")
    h = arr["A.host"]
    E = f(h - arr["A." + both])
    Ea = f(h - arr["B.hostB"])
    out = {"E": E, "E_alt": Ea}
    with np.errstate(divide="ignore", invalid="ignore"):
        den = np.where(np.asarray(E) > 0.25, E, np.nan) if si is not None else (E if abs(E) > 1e-9 else float("nan"))
        dena = np.where(np.asarray(Ea) > 0.25, Ea, np.nan) if si is not None else (Ea if abs(Ea) > 1e-9 else float("nan"))
        out["c_S"] = f(h - arr["A." + sub]) / den
        out["c_kv"] = f(h - arr["A." + kv]) / den
        out["c_S_alt"] = f(h - arr["A." + sub]) / dena
        out["c_kv_alt"] = f(h - arr["A." + kv]) / dena
        out["c_same"] = f(h - arr["A.same"]) / den
        out["c_rand"] = f(h - arr["A." + grid + "1"]) / den
        Mm = arr["_randm_" + fam]
        out["c_randm"] = f(h - Mm) / den
        if fam == "R":
            out["c_S_S"] = f(h - arr["A.subRS"]) / den
            out["c_S_C"] = f(h - arr["A.subRC"]) / den
        else:
            out["c_S_S"] = f(h - arr["A.subSS"]) / den
            out["c_S_C"] = f(h - arr["A.subSC"]) / den
        Ei = f(arr["B.bothB"] - arr["B.hostB"])
        deni = np.where(np.asarray(Ei) != 0, Ei, np.nan) if si is not None else (Ei if abs(Ei) > 1e-9 else float("nan"))
        out["ins_S"] = f(arr["B.subB"] - arr["B.hostB"]) / deni
        out["ins_kv"] = f(arr["B.kvB"] - arr["B.hostB"]) / deni
    out["pacc"] = f((h > arr["B.hostB"]).astype(float))
    if fam == "S" and k > 0:                                  # the insertion batch at k > 0 is the REPLY insertion: not defined for the source closures
        for kk in ("E_alt", "c_S_alt", "c_kv_alt", "pacc", "ins_S", "ins_kv"):
            out[kk] = float("nan") if si is None else np.full(len(np.atleast_1d(out["E"])), np.nan)
    out["y"] = out["c_S"] - out["c_kv"]
    out["y_alt"] = out["c_S_alt"] - out["c_kv_alt"]
    out["I"] = 1.0 - out["c_S"] - out["c_kv"]
    return out


def label_of(E, pacc, cS, cK, cr, cm, lang=False, gate_pacc=True):
    """vectorised cell label from (possibly bootstrap) quantities."""
    E, pacc, cS, cK, cr, cm = [np.asarray(x, float) for x in (E, pacc, cS, cK, cr, cm)]
    gate = (E >= E_MIN) & ((pacc >= PACC_MIN) if gate_pacc else True)
    y = cS - cK
    ctrl = np.maximum(np.abs(cr), np.abs(cm))
    st = gate & (y >= Y_MIN) & (cS >= WIN_MIN)
    ok = (ctrl <= cS / 2) | lang
    lab = np.full(E.shape, "NEITHER", dtype=object)
    lab[gate & (y <= -Y_MIN) & (cK >= WIN_MIN)] = "ATTN"
    lab[st & ok] = "STATE"
    lab[st & ~ok] = "STATE_NS"
    lab[~gate | np.isnan(y)] = "NOT_TESTABLE"
    return lab


def cell_stats(cell, si, qi, fams):
    arr = arrays(cell)
    for fam, grid, sub in (("R", "rg", "subR"), ("S", "rs", "subS")):
        if fam in fams:
            arr["_randm_" + fam], arr["_ratio_" + fam], _ = pick_matched(arr, sub, grid, sub)
    res = {}
    for fam in fams:
        pt = quantities(arr, fam, cell["k"])
        bt = quantities(arr, fam, cell["k"], si, qi)
        res[fam] = dict(point=pt, boot=bt, ratio_med=float(np.nanmedian(arr["_ratio_" + fam])))
    return res, arr


def lang_flag(typ):
    return typ == "lang"


def cell_labels(res, typ, fam, gate_pacc=True):
    p, b = res[fam]["point"], res[fam]["boot"]
    pt = str(label_of(p["E"], p["pacc"], p["c_S"], p["c_kv"], p["c_rand"], p["c_randm"], lang_flag(typ), gate_pacc))
    lb = label_of(b["E"], b["pacc"], b["c_S"], b["c_kv"], b["c_rand"], b["c_randm"], lang_flag(typ), gate_pacc)
    pta = str(label_of(p["E_alt"], p["pacc"], p["c_S_alt"], p["c_kv_alt"], p["c_rand"], p["c_randm"], lang_flag(typ), gate_pacc))
    return pt, lb, pta


# ------------------------------------------------------------------------------------------------------------------------------ verdicts
def pair_label(l1, l2):
    if l1 == "NOT_TESTABLE" or l2 == "NOT_TESTABLE":
        return "NOT_TESTABLE"
    return l1 if l1 == l2 else "UNSTABLE"


def verdict_T1(pl):
    cells = [pl[(m, t)] for m in MODELS for t in ("sent", "topic")]
    testable = [c for c in cells if c != "NOT_TESTABLE"]
    if len(testable) >= 3 and all(c == "STATE" for c in testable):
        return "T1_SUPPORTED"
    if sum(c in ("ATTN", "NEITHER") for c in testable) >= 2:
        return "T1_REFUTED"
    return "T1_OPEN"


def verdict_T2(pl):
    testable = [c for c in (pl[(m, "copyR")] for m in MODELS) if c != "NOT_TESTABLE"]
    if any(c == "STATE" for c in testable):
        return "T2_REFUTED"
    if testable and all(c == "ATTN" for c in testable):
        return "T2_HOLDS"
    return "T2_OPEN"


def verdict_T3(pl):
    cells = [pl[(m, "lang")] for m in MODELS]
    if all(c == "STATE" for c in cells):
        return "CONTROL_PASS"
    if any(c == "NOT_TESTABLE" for c in cells):
        return "CONTROL_NOT_TESTABLE"
    return "CONTROL_FAIL"


def verdicts(pl):
    return verdict_T1(pl), verdict_T2(pl), verdict_T3(pl)


# ------------------------------------------------------------------------------------------------------------------------------ io
def load_variants(outdir, tag):
    p = Path(outdir) / f"variants_{tag}.json"
    return json.load(open(p)) if p.exists() else {t: 0 for t in D.TYPES}


def fmt(x, w=6, d=2):
    return f"{x:{w}.{d}f}" if x == x else " " * (w - 3) + "nan"


def pilot(outdir, tags):
    for tag in tags:
        p = Path(outdir) / f"{tag}_pilot.json"
        if not p.exists():
            continue
        Rj = json.load(open(p))
        lines = [f"PILOT {tag}  (12 units per cell; unscored; testable = E >= 1, paired accuracy >= 0.75)"]
        info = {}
        for key, cell in sorted(Rj["cells"].items()):
            typ, v, k = cell["typ"], cell["v"], cell["k"]
            res, arr = cell_stats(cell, *boot_idx(cell["n_src"], cell["n_q"], 1), ["R"] if k > 0 else ["S"])
            fam = "R" if k > 0 else "S"
            q = res[fam]["point"]
            test = q["E"] >= E_MIN and q["pacc"] >= PACC_MIN
            info[(typ, v, k)] = test
            lines.append(f"{key:14s} fam {fam} E {fmt(q['E'])} E_alt {fmt(q['E_alt'])} pacc {fmt(q['pacc'])} testable {test!s:5s} | c_S {fmt(q['c_S'])} c_kv {fmt(q['c_kv'])} "
                         f"same {fmt(q['c_same'])} rand {fmt(q['c_rand'])} randm {fmt(q['c_randm'])} ratio {fmt(res[fam]['ratio_med'])} | max mass {np.nanmax(arr['mA.host']):.2f}")
        var = {}
        for typ in D.TYPES:
            vs = [v for v in range(D.NV[typ]) if (typ, v, KP) in info]
            ok = [v for v in vs if info[(typ, v, KP)]]
            var[typ] = ok[0] if ok else 0
        (Path(outdir) / f"variants_{tag}.json").write_text(json.dumps(var))
        lines.append("variants (rule: lowest variant testable at k = 16, else v0): " + json.dumps(var))
        (Path(outdir) / f"pilot_{tag}.txt").write_text("\n".join(lines) + "\n")
        print("\n".join(lines))


def score(outdir, tags):
    allres, lines = {}, []
    labels = {}                                           # (tag, typ, k, draw) -> (point label, boot labels, alt label)
    for tag in tags:
        var = load_variants(outdir, tag)
        for d in ("d1", "d2"):
            p = Path(outdir) / f"{tag}_{d}.json"
            if not p.exists():
                continue
            Rj = json.load(open(p))
            idx_cache = {}
            for typ in D.TYPES:
                v = var.get(typ, 0)
                for k in D.ks_for(typ, v):
                    cell = Rj["cells"].get(f"{typ}.v{v}.k{k}")
                    if cell is None:
                        continue
                    sh = (cell["n_src"], cell["n_q"])
                    if sh not in idx_cache:
                        idx_cache[sh] = boot_idx(*sh, SEEDS[d])
                    fams = (["R"] if k > 0 else []) + (["S"] if cell["units"][0]["A"].get("subS") is not None else [])
                    res, arr = cell_stats(cell, *idx_cache[sh], fams)
                    allres[(tag, typ, v, k, d)] = res
                    for fam in fams:
                        pt, lb, pta = cell_labels(res, typ, fam, gate_pacc=(fam == "R" or k == 0))
                        labels[(tag, typ, v, k, d, fam)] = (pt, lb, pta)
    # ------------------------------------------------------------------ table
    lines.append("# ZP5 registered analysis (reply closures: R; source closures: S, descriptive)")
    lines.append("tag type v k fam | draw: E E_alt pacc c_S c_kv y I c_same c_rand c_randm (ratio) ins_S ins_kv | label (flip share) alt-label")
    for key in sorted(allres):
        tag, typ, v, k, d = key
        for fam, r in allres[key].items():
            q = r["point"]
            pt, lb, pta = labels[(tag, typ, v, k, d, fam)]
            flip = float(np.mean(lb == pt))
            lines.append(f"{tag:8s} {typ:6s} v{v} k{k:<2d} {fam} {d}: E {fmt(q['E'])} Ealt {fmt(q['E_alt'])} pacc {fmt(q['pacc'])} cS {fmt(q['c_S'])} ckv {fmt(q['c_kv'])} y {fmt(q['y'])} I {fmt(q['I'])} "
                         f"same {fmt(q['c_same'])} rand {fmt(q['c_rand'])} randm {fmt(q['c_randm'])} ({fmt(r['ratio_med'])}) cS_S {fmt(q['c_S_S'])} cS_C {fmt(q['c_S_C'])} "
                         f"insS {fmt(q['ins_S'])} inskv {fmt(q['ins_kv'])} | {pt} ({flip:.2f}) alt {pta}")
    # ------------------------------------------------------------------ pair labels and verdicts at k = 16
    plbl, flips = {}, {}
    for tag in tags:
        for typ in D.TYPES:
            v = load_variants(outdir, tag).get(typ, 0)
            l1, l2 = labels.get((tag, typ, v, KP, "d1", "R")), labels.get((tag, typ, v, KP, "d2", "R"))
            if l1 is None or l2 is None:
                plbl[(tag, typ)] = "NOT_TESTABLE"
                continue
            plbl[(tag, typ)] = pair_label(l1[0], l2[0])
            # both draws' resampled labels must reproduce the pair label (independent index arrays across draws)
            n = min(len(l1[1]), len(l2[1]))
            pb = np.array([pair_label(a, b) for a, b in zip(l1[1][:n], l2[1][:n])], dtype=object)
            flips[(tag, typ)] = float(np.mean(pb == plbl[(tag, typ)]))
    lines.append("\n# pair labels at k = 16 (both draws; share of joint resamples that reproduce it)")
    for tag in tags:
        for typ in D.TYPES:
            lines.append(f"{tag:8s} {typ:6s} v{load_variants(outdir, tag).get(typ, 0)}: {plbl[(tag, typ)]:13s} resample share {flips.get((tag, typ), float('nan')):.2f}")
    vd = verdicts(plbl) if all((m, t) in plbl for m in MODELS for t in D.TYPES) else ("n/a", "n/a", "n/a")
    lines.append(f"\nVERDICTS (registered): {vd[0]} | {vd[1]} | {vd[2]}")
    # resample distribution of the verdicts
    dist = {}
    if all((m, t) in plbl for m in MODELS for t in D.TYPES):
        nmin = NB
        pbs = {}
        for tag in tags:
            for typ in D.TYPES:
                v = load_variants(outdir, tag).get(typ, 0)
                l1, l2 = labels[(tag, typ, v, KP, "d1", "R")], labels[(tag, typ, v, KP, "d2", "R")]
                n = min(len(l1[1]), len(l2[1]))
                pbs[(tag, typ)] = [pair_label(a, b) for a, b in zip(l1[1][:n], l2[1][:n])]
                nmin = min(nmin, n)
        for i in range(nmin):
            vv = verdicts({kk: pbs[kk][i] for kk in pbs})
            for name in vv:
                dist[name] = dist.get(name, 0) + 1
        dist = {kk: round(vv / nmin, 3) for kk, vv in dist.items()}
    lines.append("resample distribution of the verdict strings (share of 2,000 joint resamples): " + json.dumps(dist, sort_keys=True))
    Path(outdir, "an_scored.txt").write_text("\n".join(lines) + "\n")
    Path(outdir, "an_scored.json").write_text(json.dumps(dict(pair_labels={f"{a}.{b}": c for (a, b), c in plbl.items()}, verdicts=vd, resample_dist=dist,
                                                              flips={f"{a}.{b}": c for (a, b), c in flips.items()},
                                                              cells={f"{kk[0]}.{kk[1]}.v{kk[2]}.k{kk[3]}.{kk[4]}": {fam: r["point"] for fam, r in v.items()} for kk, v in allres.items()}), default=float))
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------------------------------------ selfcheck
def synth_units(ns, nq, shape, rng, host_mu=6.0):
    """synthetic cell: shape = dict(cS, ckv, cr) target closures with E = host_mu (bothR = host - E); hostB = host - E."""
    units = []
    E = host_mu
    for s in range(ns):
        for j in range(nq):
            nz = lambda: float(rng.normal(0, 0.2))
            h = 3.0 + nz()
            A = {"host": h, "bothR": h - E + nz(), "subR": h - shape["cS"] * E + nz(), "kvR": h - shape["ckv"] * E + nz(), "same": h + nz(), "subRS": h, "subRC": h}
            for i, c in enumerate(SC):
                A[f"rg{i}"] = h - shape["cr"] * E * c + nz()
            B = {"hostB": h - E + nz(), "subB": h + nz(), "kvB": h + nz(), "bothB": h + nz()}
            units.append(dict(s=s, j=j, k=16, A={n: [x, 0.0, 1.0 + (i if n.startswith("rg") else 0.0) + 5.0] for i, (n, x) in enumerate(A.items())},
                              B={n: [x, 0.0, 1.0] for n, x in B.items()}))
    return dict(typ="x", v=0, k=16, n_src=ns, n_q=nq, units=units)


def selfcheck():
    rng = np.random.default_rng(0)
    worlds = {"STATE": dict(cS=0.9, ckv=0.1, cr=0.05), "STATE_NS": dict(cS=0.9, ckv=0.1, cr=0.6), "ATTN": dict(cS=0.1, ckv=0.9, cr=0.0), "NEITHER": dict(cS=0.1, ckv=0.1, cr=0.0)}
    for want, sh in worlds.items():
        cell = synth_units(24, 4, sh, rng)
        si, qi = boot_idx(24, 4, 1)
        res, _ = cell_stats(cell, si, qi, ["R"])
        pt, lb, _ = cell_labels(res, "x", "R")
        assert pt == want, (want, pt, res["R"]["point"])
    cell = synth_units(24, 4, worlds["STATE"], rng, host_mu=0.3)
    res, _ = cell_stats(cell, *boot_idx(24, 4, 1), ["R"])
    assert cell_labels(res, "x", "R")[0] == "NOT_TESTABLE"
    # verdict machinery: every registered string
    S, A, N, X, U = "STATE", "ATTN", "NEITHER", "NOT_TESTABLE", "UNSTABLE"

    def world(sent, topic, copy, lang):
        pl = {}
        for m in MODELS:
            pl[(m, "sent")], pl[(m, "topic")], pl[(m, "copyR")], pl[(m, "lang")] = sent, topic, copy, lang
        return pl
    assert verdicts(world(S, S, A, S)) == ("T1_SUPPORTED", "T2_HOLDS", "CONTROL_PASS")
    assert verdicts(world(A, N, S, A))[0] == "T1_REFUTED" and verdicts(world(A, N, S, A))[1] == "T2_REFUTED" and verdicts(world(A, N, S, A))[2] == "CONTROL_FAIL"
    assert verdicts(world(X, S, N, X)) == ("T1_OPEN", "T2_OPEN", "CONTROL_NOT_TESTABLE")
    assert verdicts(world(U, U, X, S))[0] == "T1_OPEN"
    print("selfcheck passed: labels STATE / STATE_NS / ATTN / NEITHER / NOT_TESTABLE and verdicts T1_{SUPPORTED, REFUTED, OPEN}, T2_{HOLDS, REFUTED, OPEN}, CONTROL_{PASS, FAIL, NOT_TESTABLE} reachable")


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "selfcheck":
        selfcheck()
    elif mode == "pilot":
        pilot(sys.argv[2], sys.argv[3:])
    elif mode == "score":
        score(sys.argv[2], sys.argv[3:])
