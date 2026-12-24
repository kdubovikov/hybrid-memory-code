"""pub41 ZN3 analysis (registration: [record ZN3, not released]).  Numpy only; reads job outputs of experiments/identities/frozen_network/run_qwen.py in results/frozen_network/.
Usage:
  python experiments/identities/frozen_network/analyze.py draw FILE PAIR     per-file statistics for one language pair (PAIR = frde | ende) or for lists (PAIR = lists): conditions, labels, gates, 30-seed label robustness; writes FILE.PAIR.an.json
  python experiments/identities/frozen_network/analyze.py screen FILE PAIR   the same on unscored par / pilot files (point estimates and quick CIs; no verdict)
  python experiments/identities/frozen_network/analyze.py repro FILE ZM1FILE the identity of this job's N0 arms with ZM1's N0 arms on the same par rows (max abs diff over the 9 readout columns)
  python experiments/identities/frozen_network/analyze.py mamba FILE VAR [quick] / mamba_repro FILE ZM2FILE VAR / mamba_verdict MANIFEST   the Mamba2 analogue (experiments/identities/frozen_network/run_mamba2.py outputs; VAR = lang | fact; manifest {"lang": [d1, d2], "fact": [d1, d2]})
  python experiments/identities/frozen_network/analyze.py verdict MANIFEST   the registered verdicts from a manifest json {"4B": {"frde": [f1, f2], "ende": [f1, f2], "lists": [f1, f2]}, "9B": {...}} (draw files in order n1, n2)
Definitions (all fixed in the registration before any scored output).  Rows = (query, context, direction) cells (language) or (prompt, donor) rows (lists); crossed bootstrap over contexts and queries within each
direction (hybridmem.language_margin_analysis.Cells), lists: prompts within each list condition; 2,000 resamples, seed 41199, 95 % percentile CIs, every statistic on the same resamples; robustness: 30 other seeds (41300-41329) x 300 resamples.
Readouts: yL = mean-logit contrast donor minus host class (primary; linear in the logits); M = class log-mass ratio (list margin for lists).  eff_c(arm) = readout(arm, c) - readout(host, c).
Valid row = N0 effect of J >= 2.0 nats on M and >= 0.5 on yL.  For a condition c: rho_late(c) = median over rows with eff_c(J) > 0 and eff_c(J) >= 0.25 eff_N0(J) of (sum of the 8 single-layer effects) / eff_c(J);
eff_left(c) = median over valid rows of eff_c(J) / eff_N0(J); retained(c) = share of valid rows passing the filter.  rho_nofilter = the same ratio over valid rows with eff_c(J) > 0 only (descriptive)."""
from hybridmem import paths
import json, os, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import language_margin_analysis as A38

NB = 2000
SEED = int(os.environ.get("ZN3_SEED", 41199))
VALID_M, VALID_Y = 2.0, 0.5
LATE = list(range(17, 25))
SING = [f"s{i}x1" for i in LATE]
CONDS = ["N0", "GL", "GLm", "ML", "O2", "O2L", "N7L"]
PAIRS = {"frde": ["fr2de", "de2fr"], "ende": ["en2de", "de2en"]}
CLAUSE_C_FILE = paths.RESULTS / "frozen_network" / "clauseC.json"
ci, med = A38.ci, A38.med
LAMARMS = {"Jd": 1.0 / 16, "Jq": 0.25, "Jh": 0.5, "J": 1.0}


def clause_c():
    """clause C (retention requirement for GATE_CURVATURE): registered iff the pilot / par rows show GL keeps >= 0.5 (written by the pre-scoring addendum; absent = not registered)"""
    try:
        return bool(json.load(open(CLAUSE_C_FILE))["clause_c"])
    except Exception:
        return False


# ---------------------------------------------------------------------------------------------------------------------------- loading
class ListCells:
    def __init__(self, groups):
        self.groups = groups
        self.n = sum(len(r) for g in groups for r in g)

    def boot(self, rng, B):
        for _ in range(B):
            out = []
            for g in self.groups:
                for j in rng.integers(0, len(g), len(g)):
                    out.append(g[j])
            yield np.concatenate(out)


def readouts(arr, cols, donor, host):
    if cols[0] == "m":
        return arr[:, 0], arr[:, 1]
    return arr[:, cols.index(f"S_{donor}")] - arr[:, cols.index(f"S_{host}")], arr[:, cols.index(f"Lmean_S_{donor}")] - arr[:, cols.index(f"Lmean_S_{host}")]


def load(path, pair):
    R = json.load(open(path))
    D = dict(R=R, part=R["part"], model=R["model"], draw=R["draw"], mode=R["mode"], pair=pair)
    cols = R["read_cols"]
    X, diag = {}, []
    if R["part"] == "lang":
        dirs = [d for d in R["dirs"] if d in PAIRS[pair]]
        assert dirs, (pair, R["dirs"])
        dl, cl, ql, rowsX = [], [], [], {}
        cid = {c: i for i, c in enumerate(R["ctxs"])}
        qid = {q: i for i, q in enumerate(R["queries"])}
        for d in dirs:
            info = R["dir_info"][d]
            for bi, b in enumerate(R["batches"][d]):
                for c in b["cids"]:
                    for q in b["qids"]:
                        dl.append(d); cl.append(cid[c]); ql.append(qid[q])
                for c_, arms in R["res"][d][bi].items():
                    for n, arr in arms.items():
                        M, y = readouts(np.array(arr), cols, info["donor"], info["host"])
                        rowsX.setdefault((c_, n), []).append(np.stack([M, y], 1))
                diag.append(R["diag"][d][bi])
        X = {k: np.concatenate(v) for k, v in rowsX.items()}
        D["cells"] = A38.Cells(dl, cl, ql)
        D["N"] = len(dl)
    else:
        recs = [r for r in R["lists"] if r.get("res")]
        rowsX, grp = {}, {}
        for i, r in enumerate(recs):
            for c_, arms in r["res"].items():
                for n, v in arms.items():
                    rowsX.setdefault((c_, n), []).append(v)
            diag.append(r["diag"])
            grp.setdefault(r["cond"], {}).setdefault(r["idx"], []).append(i)
        X = {k: np.array(v) for k, v in rowsX.items()}
        D["cells"] = ListCells([[np.array(ix) for ix in g.values()] for g in grp.values()])
        D["N"] = len(recs)
        D["n_prompts"] = sum(len(g) for g in grp.values())
    D["X"], D["diag"] = X, diag
    return D


def prep(D):
    X = D["X"]
    eff = {}
    for k, kind in ((1, "y"), (0, "M")):
        eff[kind] = {c: {n: X[(c, n)][:, k] - X[(c, "host")][:, k] for (cc, n) in X if cc == c and n != "host"} for c in CONDS if any(cc == c for (cc, _) in X)}
    D["eff"] = eff
    D["v0"] = (eff["M"]["N0"]["J"] >= VALID_M) & (eff["y"]["N0"]["J"] >= VALID_Y)
    return D


# ---------------------------------------------------------------------------------------------------------------------------- statistics on a resample
def _ratio_stats(ec, e0J, v0, ii, key, o, sing):
    eJ = ec["J"]
    ok = v0 & (eJ > 0) & (eJ >= 0.25 * e0J)
    num = sum(ec[s] for s in sing)
    with np.errstate(invalid="ignore", divide="ignore"):
        rho = np.where(ok, num / np.where(eJ == 0, np.nan, eJ), np.nan)
        rho_nf = np.where(v0 & (eJ > 0), num / np.where(eJ == 0, np.nan, eJ), np.nan)
        left = np.where(v0, eJ / np.where(e0J == 0, np.nan, e0J), np.nan)
    o[f"{key}|rho"] = med(rho[ii])
    o[f"{key}|rho_nf"] = med(rho_nf[ii])
    o[f"{key}|left"] = med(left[ii])
    o[f"{key}|ret"] = float(ok[ii][v0[ii]].mean()) if v0[ii].any() else np.nan


def stats_idx(D, ii, full=True):
    v0 = D["v0"]
    o = {"n_valid": float(v0[ii].sum())}
    for kind in ("y", "M") if full else ("y",):
        eff = D["eff"][kind]
        e0J = eff["N0"]["J"]
        for c in eff:
            if "J" not in eff[c] or not all(s in eff[c] for s in D.get("sing", SING)):
                continue
            if not full and c not in ("N0", "GL"):
                continue
            _ratio_stats(eff[c], e0J, v0, ii, f"{kind}|{c}", o, D.get("sing", SING))
    if full:
        # first-order consistency of the gate linearisation about the host: relative |y_GL - y_N0| / |eff_N0| at four doses (valid rows)
        for nm in LAMARMS:
            with np.errstate(invalid="ignore", divide="ignore"):
                rel = np.where(v0, np.abs(D["eff"]["y"]["GL"][nm] - D["eff"]["y"]["N0"][nm]) / np.maximum(np.abs(D["eff"]["y"]["N0"][nm]), 1e-6), np.nan)
            o[f"fo|{nm}"] = med(rel[ii])
    return o


def boot_stats(D, seed, B, full=True):
    cells = D["cells"]
    p = stats_idx(D, np.arange(cells.n), full)
    rng = np.random.default_rng(seed)
    bs = [stats_idx(D, ii, full) for ii in cells.boot(rng, B)]
    return {k: dict(est=(round(float(p[k]), 4) if np.isfinite(p[k]) else None), ci=ci([b[k] for b in bs])) for k in p}


def labels(S, cc, cond="GL"):
    """registered per-draw label from the boot_stats dictionary (cond = GL registered; GLm descriptive).  Rules as in the registration."""
    est = lambda k: S[k]["est"]
    lo = lambda k: S[k]["ci"][0]
    ok = lambda x: x is not None
    rho, left, ret = f"y|{cond}|rho", f"y|{cond}|left", f"y|{cond}|ret"
    pre = bool(ok(est("y|N0|rho")) and est("y|N0|rho") < 0.5)
    core = bool(pre and ok(est(rho)) and est(rho) >= 0.8 and ok(lo(rho)) and lo(rho) >= 0.6)
    curv = bool(core and ((not cc) or (ok(est(left)) and est(left) >= 0.5)))
    route = bool(ok(est(rho)) and est(rho) < 0.6 and ok(est(left)) and est(left) >= 0.5)
    label = "GATE_CURVATURE" if curv else ("ROUTE_ONLY_CONFIRMED" if route else "NEITHER")
    desc = dict(precondition_rho_N0_lt_0p5=pre, curvature_without_clauseC=core, curvature_with_clauseC=bool(core and ok(est(left)) and est(left) >= 0.5),
                curvature_with_retained_rows_ge_0p5=bool(curv and ok(est(ret)) and est(ret) >= 0.5), route_with_retained_rows_ge_0p5=bool(route and ok(est(ret)) and est(ret) >= 0.5))
    return dict(label=label, GATE_CURVATURE=curv, ROUTE_ONLY_CONFIRMED=route, desc=desc)


def identity(D):
    mx = {}
    for dg in D["diag"]:
        for k, v in dg.items():
            if v is not None:
                mx[k] = max(mx.get(k, 0.0), float(v))
    return mx


def gates(S, ident):
    """stop gates (registration, section Controls): identity < 1e-3; N7L exactly linear (final-residual relations < 1e-3, rho_late(N7L) in [0.98, 1.02]);
    first-order consistency of GL about the host: fo(Jd) <= max(0.25 fo(J), 0.02)."""
    g = {}
    idk = [k for k in ident if k.endswith("hostrep") or k.endswith("host_vs_N0") or k in ("GLm_Jhrep", "GLm_Jh_vs_N0")]
    g["identity_max"] = max(ident[k] for k in idk) if idk else None
    g["identity_ok"] = bool(idk and g["identity_max"] < 1e-3)
    nk = [k for k in ident if k.startswith("N7L_hfin")]
    g["N7L_hfin_max"] = max(ident[k] for k in nk) if nk else None
    r7 = S.get("y|N7L|rho", {}).get("est")
    g["N7L_rho"] = r7
    g["N7L_ok"] = bool(nk and g["N7L_hfin_max"] < 1e-3 and r7 is not None and 0.98 <= r7 <= 1.02)
    fJ, fd = S["fo|J"]["est"], S["fo|Jd"]["est"]
    g["fo_J"], g["fo_Jd"] = fJ, fd
    g["first_order_ok"] = bool(fJ is not None and fd is not None and fd <= max(0.25 * fJ, 0.02))
    g["all_ok"] = bool(g["identity_ok"] and g["N7L_ok"] and g["first_order_ok"])
    return g


def do_file(path, pair, nseed=30, quick=False):
    D = prep(load(path, pair))
    cc = clause_c()
    out = dict(file=path, model=D["model"], draw=D["draw"], part=D["part"], pair=pair, n_rows=D["N"], n_valid=int(D["v0"].sum()), clause_c_registered=cc)
    S = boot_stats(D, SEED, 300 if quick else NB)
    out["stats"] = S
    out["labels"] = labels(S, cc, "GL")
    out["labels_GLm_descriptive"] = labels(S, cc, "GLm")
    out["identity_max"] = identity(D)
    out["gates"] = gates(S, out["identity_max"])
    flips, labs = 0, []
    for s in range(nseed):
        Ss = boot_stats(D, 41300 + s, 300, full=False)
        L_ = labels(Ss, cc, "GL")
        labs.append(L_["label"])
        flips += L_["label"] != out["labels"]["label"]
    vals, cnt = np.unique(labs, return_counts=True)
    out["seed_robustness"] = dict(n_seeds=nseed, flip_rate=round(flips / nseed, 3), labels={str(v): int(c) for v, c in zip(vals, cnt)})
    return out, D


def fmt(o):
    S = o["stats"]
    f = lambda k: f"{S[k]['est']}[{S[k]['ci'][0]},{S[k]['ci'][1]}]"
    L = o["labels"]
    lines = [f"[{o['draw']}] {o['model']} {o['part']}/{o['pair']} rows {o['n_rows']} valid {o['n_valid']}  LABEL {L['label']}  (clause C registered: {o['clause_c_registered']}; desc {[k for k, v in L['desc'].items() if v]})  "
             f"GLm label {o['labels_GLm_descriptive']['label']}  seed flip rate {o['seed_robustness']['flip_rate']} {o['seed_robustness']['labels']}"]
    for kind in ("y", "M"):
        lines.append(f"  rho_late ({kind}) / eff left / retained: " + "  ".join(f"{c} {f(f'{kind}|{c}|rho')} L{S[f'{kind}|{c}|left']['est']} R{S[f'{kind}|{c}|ret']['est']}" for c in CONDS if f"{kind}|{c}|rho" in S))
    lines.append("  rho_nofilter (y): " + "  ".join(f"{c} {S[f'y|{c}|rho_nf']['est']}" for c in CONDS if f"y|{c}|rho_nf" in S))
    lines.append("  first-order check GL vs N0 (relative |y_GL - y_N0| / |eff_N0|): " + "  ".join(f"{k.split('|')[1]} {S[k]['est']}" for k in S if k.startswith("fo|")))
    lines.append("  gates: " + json.dumps(o["gates"]))
    lines.append("  identity (max over batches): " + json.dumps({k: round(v, 6) for k, v in o["identity_max"].items()}))
    return "\n".join(lines)


def do_repro(mine, zm1):
    """identity of this job's N0 arms (host, J, s17x1..s24x1) with ZM1's N0 arms on the same par rows (same queries, contexts, directions, batch layout): max abs diff over the 9 readout columns"""
    A, B = json.load(open(mine)), json.load(open(zm1))
    out = {}
    for d in A["dirs"]:
        if d not in B["res"]:
            continue
        for bi in range(len(A["res"][d])):
            for am in ["host", "J"] + SING:
                out[f"{d}|{bi}|{am}"] = float(np.abs(np.array(A["res"][d][bi]["N0"][am]) - np.array(B["res"][d][bi]["N0"][am])).max())
    mx = max(out.values())
    print("repro max abs diff", mx, "worst", max(out, key=out.get))
    Path(mine + ".repro.json").write_text(json.dumps(dict(max=mx, detail=out)))


# ---------------------------------------------------------------------------------------------------------------------------- verdicts
def do_verdict(manifest):
    M = json.load(open(manifest))
    cc = clause_c()
    cells, ctrl, out = {}, {}, dict(clause_c_registered=cc, models={})
    for model, V in M.items():
        res = {}
        for var in ("frde", "ende", "lists"):
            if var not in V:
                continue
            pair = "lists" if var == "lists" else var
            per = []
            for p in V[var]:
                o, _ = do_file(p, pair)
                per.append(o)
                print(fmt(o))
                Path(p + f".{pair}.an.json").write_text(json.dumps(o))
            res[var] = per
        mo = {}
        for var in ("frde", "ende"):
            if var not in res:
                continue
            labs = [o["labels"]["label"] for o in res[var]]
            mo[var] = dict(draw_labels=labs, established=(labs[0] if len(set(labs)) == 1 else "UNSTABLE"), n_valid=[o["n_valid"] for o in res[var]],
                           flips=[o["seed_robustness"]["flip_rate"] for o in res[var]], gates_ok=[o["gates"]["all_ok"] for o in res[var]],
                           GLm_labels=[o["labels_GLm_descriptive"]["label"] for o in res[var]])
        if "lists" in res:
            rl = [o["stats"]["y|GL|rho"]["est"] for o in res["lists"]]
            mo["lists_control"] = dict(rho_GL=rl, rho_N0=[o["stats"]["y|N0|rho"]["est"] for o in res["lists"]], left_GL=[o["stats"]["y|GL|left"]["est"] for o in res["lists"]],
                                       passes=bool(all(r is not None and 0.8 <= r <= 1.25 for r in rl)), gates_ok=[o["gates"]["all_ok"] for o in res["lists"]])
        out["models"][model] = mo
    # headline (registered): the fr / de cells of both models decide; en / de is the replication; the lists control must pass in a model for its label to count
    dec = {}
    for model, mo in out["models"].items():
        lab = mo.get("frde", {}).get("established")
        c_ok = mo.get("lists_control", {}).get("passes")
        g_ok = all(mo.get("frde", {}).get("gates_ok", [False]))
        dec[model] = lab if (c_ok and g_ok) else ("CONTROL_OR_GATE_FAILED(" + str(lab) + ")")
    labs = list(dec.values())
    if labs and all(l == "GATE_CURVATURE" for l in labs):
        head = "CURVATURE"
    elif labs and all(l == "ROUTE_ONLY_CONFIRMED" for l in labs):
        head = "ROUTE_ONLY"
    elif labs and all(l == "NEITHER" for l in labs):
        head = "NEITHER"
    else:
        head = "MIXED_OR_UNRESOLVED"
    out["fr_de_established_by_model"] = dec
    out["headline"] = head
    out["ende_same_as_frde"] = {m_: mo.get("ende", {}).get("established") == mo.get("frde", {}).get("established") for m_, mo in out["models"].items()}
    print(json.dumps({k: v for k, v in out.items() if k != "models"}, indent=1))
    print(json.dumps(out["models"], indent=1))
    Path(manifest + ".verdict.json").write_text(json.dumps(out, indent=1))


# ---------------------------------------------------------------------------------------------------------------------------- Mamba2 analogue (experiments/identities/frozen_network/run_mamba2.py outputs)
def load_mamba(path, var):
    """one output file, one variable (lang: block b2, fact: block b3); units = rows; clusters: lang = topic x query crossed within each direction, fact = item"""
    from hybridmem import late_block_swap_analysis as A40
    R = json.load(open(path))
    us = R["vars"][var]["units"]
    X = {}
    for k in us[0]["raw"]:
        c_, n = k.split("|")
        X[(c_, n)] = np.array([A40.push(var, u["meta"], u["raw"][k]) for u in us])      # [n, 2] = (M, yL)
    nb = len(R["blocks"][var])
    D = dict(R=R, part="mamba_" + var, model=R["model"], draw=R["draw"], mode=R["mode"], pair=var, X=X, N=len(us), sing=[f"s{i + 1}" for i in range(nb)], diag=[R["vars"][var]["checks"]])
    if var == "lang":
        dl = [u["meta"]["dir"] for u in us]
        D["cells"] = A38.Cells(dl, [u["meta"]["topic"] for u in us], [u["meta"]["query"] for u in us])
    else:
        D["cells"] = ListCells([[np.array([i]) for i in range(len(us))]])
    return D


def prep_mamba(D):
    D = prep(D)
    # ZM2's valid-unit rule for the mean-logit readout: M effect >= 2 nats and yL effect > 0
    D["v0"] = (D["eff"]["M"]["N0"]["J"] >= VALID_M) & (D["eff"]["y"]["N0"]["J"] > 0)
    return D


def gates_mamba(S, chk, n_layers):
    g = {}
    ids = [chk[k] for k in ("GL_hostrep", "GL_host_vs_N0", "GLm_Jhrep", "GLm_Jh_vs_N0")]
    g["identity_max"] = max(ids)
    g["N0_hostrep"] = chk["N0_hostrep"]
    g["identity_ok"] = bool(max(ids) < 1e-3 and chk["N0_hostrep"] < 1e-4)
    g["hooks_fired"] = [chk["n_rec"], chk["n_fired_min"], chk["n_fired_max"]]
    g["hooks_ok"] = bool(chk["n_rec"] == chk["n_fired_min"] == chk["n_fired_max"] == n_layers)
    fJ, fd = S["fo|J"]["est"], S["fo|Jd"]["est"]
    g["fo_J"], g["fo_Jd"] = fJ, fd
    g["first_order_ok"] = bool(fJ is not None and fd is not None and fd <= max(0.25 * fJ, 0.02))
    g["all_ok"] = bool(g["identity_ok"] and g["hooks_ok"] and g["first_order_ok"])
    return g


def do_mamba_file(path, var, nseed=30, quick=False):
    D = prep_mamba(load_mamba(path, var))
    out = dict(file=path, model=D["model"], draw=D["draw"], part=D["part"], pair=var, n_rows=D["N"], n_valid=int(D["v0"].sum()), clause_c_registered=False)
    S = boot_stats(D, SEED, 300 if quick else NB)
    out["stats"] = S
    out["labels"] = labels(S, False, "GL")
    out["labels_GLm_descriptive"] = labels(S, False, "GLm")
    out["labels_with_clauseC_descriptive"] = labels(S, True, "GL")
    out["identity_max"] = D["diag"][0]
    out["gates"] = gates_mamba(S, D["diag"][0], len(D["R"]["lins"]))
    flips, labs = 0, []
    for s in range(nseed):
        L_ = labels(boot_stats(D, 41300 + s, 300, full=False), False, "GL")
        labs.append(L_["label"])
        flips += L_["label"] != out["labels"]["label"]
    vals, cnt = np.unique(labs, return_counts=True)
    out["seed_robustness"] = dict(n_seeds=nseed, flip_rate=round(flips / nseed, 3), labels={str(v): int(c) for v, c in zip(vals, cnt)})
    return out, D


def do_mamba_repro(mine, zm2, var):
    """identity of this job's N0 arms with ZM2's N0 arms on the same units: max abs raw difference (host, the block J, the singles; ZM2's single index = layer index + 1)"""
    A, B = json.load(open(mine)), json.load(open(zm2))
    blk = A["blocks"][var]
    bname = "N0:b2" if var == "lang" else "N0:b3"
    lins = A["lins"]
    mx, worst = 0.0, None
    ua, ub = A["vars"][var]["units"], B["vars"][var]["units"]
    for j in range(len(ua)):
        ra, rb = ua[j]["raw"], ub[j]["raw"]
        assert ua[j]["meta"]["id"] == ub[j]["meta"]["id"], (ua[j]["meta"]["id"], ub[j]["meta"]["id"])
        pairs = [("N0|host", "N0:host"), ("N0|J", bname)] + [(f"N0|s{i + 1}", f"N0:s{lins.index(l) + 1}") for i, l in enumerate(blk)]
        for ka, kb in pairs:
            if kb not in rb:
                continue
            d = float(np.abs(np.array(ra[ka]) - np.array(rb[kb])).max())
            if d > mx:
                mx, worst = d, (j, ka)
    print("mamba repro max abs diff", mx, "worst", worst)
    Path(mine + f".{var}.repro.json").write_text(json.dumps(dict(max=mx, worst=worst)))


def do_mamba_verdict(manifest):
    """registered Mamba2 labels (both draws) for lang (block b2) with the fact (block b3) control; same rules as the Qwen label without clause C"""
    M = json.load(open(manifest))
    out, res = {}, {}
    for var in ("lang", "fact"):
        res[var] = []
        for p in M[var]:
            o, _ = do_mamba_file(p, var)
            print(fmt(o))
            Path(p + f".{var}.an.json").write_text(json.dumps(o))
            res[var].append(o)
    labs = [o["labels"]["label"] for o in res["lang"]]
    rl = [o["stats"]["y|GL|rho"]["est"] for o in res["fact"]]
    out["lang"] = dict(draw_labels=labs, established=(labs[0] if len(set(labs)) == 1 else "UNSTABLE"), n_valid=[o["n_valid"] for o in res["lang"]], flips=[o["seed_robustness"]["flip_rate"] for o in res["lang"]],
                       gates_ok=[o["gates"]["all_ok"] for o in res["lang"]], GLm_labels=[o["labels_GLm_descriptive"]["label"] for o in res["lang"]],
                       with_clauseC=[o["labels_with_clauseC_descriptive"]["label"] for o in res["lang"]])
    out["fact_control"] = dict(rho_GL=rl, rho_N0=[o["stats"]["y|N0|rho"]["est"] for o in res["fact"]], left_GL=[o["stats"]["y|GL|left"]["est"] for o in res["fact"]],
                               passes=bool(all(r is not None and 0.8 <= r <= 1.25 for r in rl)), gates_ok=[o["gates"]["all_ok"] for o in res["fact"]], n_valid=[o["n_valid"] for o in res["fact"]])
    testable = all(n >= 16 for n in out["lang"]["n_valid"])
    lab = out["lang"]["established"]
    out["MAMBA_LABEL"] = ("UNDERPOWERED" if not testable else (lab if (out["fact_control"]["passes"] and all(out["lang"]["gates_ok"])) else "CONTROL_OR_GATE_FAILED(" + lab + ")"))
    print(json.dumps(out, indent=1))
    Path(manifest + ".verdict.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd in ("draw", "screen"):
        o, D = do_file(sys.argv[2], sys.argv[3], quick=(cmd == "screen"), nseed=(5 if cmd == "screen" else 30))
        print(fmt(o))
        Path(sys.argv[2] + f".{sys.argv[3]}.an.json").write_text(json.dumps(o))
    elif cmd == "repro":
        do_repro(sys.argv[2], sys.argv[3])
    elif cmd == "verdict":
        do_verdict(sys.argv[2])
    elif cmd == "mamba":
        o, D = do_mamba_file(sys.argv[2], sys.argv[3], quick=(len(sys.argv) > 4 and sys.argv[4] == "quick"), nseed=(5 if len(sys.argv) > 4 and sys.argv[4] == "quick" else 30))
        print(fmt(o))
        Path(sys.argv[2] + f".{sys.argv[3]}.an.json").write_text(json.dumps(o))
    elif cmd == "mamba_repro":
        do_mamba_repro(sys.argv[2], sys.argv[3], sys.argv[4])
    elif cmd == "mamba_verdict":
        do_mamba_verdict(sys.argv[2])
