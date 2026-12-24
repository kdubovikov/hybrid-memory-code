"""pub38 ZK1 analysis (registration: [record ZK1, not released]).  Numpy only; reads the job outputs of the language-margin run (not released).
Subcommands (all print a text report and write JSON next to --out):
  qlam  FILE.json [FILE2.json ...]     Qwen lambda-grid file(s) of pub38_zk1_lam.py (one draw each)         -> part A
  olmo  FILE.json [...]                Olmo file(s) of pub38_zk1_olmo.py                                      -> parts A + B for Olmo
  ig    BASE [BASE2 ...]               IG job outputs: BASE_{dir}_{dir}_inst.npz + BASE_{dir}_meta_{dir}.json (one base per job, the two directions of a draw are two bases that are pooled; give both)  -> parts B + C
Unit/bootstrap: queries and contexts resampled crossed within each direction, 2000 resamples, seed 38199, 95 % percentile CIs."""
import argparse, json, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem.labelers_four_languages import lang_label4
from hybridmem.labelers import lang_label

LAMG = [0.0, 0.1, 0.2, 0.25, 0.3, 0.4, 0.5, 0.6, 0.7, 0.75, 0.8, 0.9, 1.0]
LI = {"fr": 0, "de": 1, "en": 2}
NB = 2000
NT = 8
VALID = 2.0                    # nats: valid-row rule for ratio statistics (ZJ6's registered rule)


def col(readout, lang):
    return (0 if readout == "S" else 3) + LI[lang]


def M_of(rd, D, H, readout="S"):
    rd = np.asarray(rd, float)
    return rd[..., col(readout, D)] - rd[..., col(readout, H)]


def rankdata(x):
    x = np.asarray(x, float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    xs = x[o]
    i = 0
    while i < len(x):
        j = i
        while j + 1 < len(x) and xs[j + 1] == xs[i]:
            j += 1
        r[o[i:j + 1]] = (i + j) / 2.0 + 1
        i = j + 1
    return r


def spearman(a, b):
    if len(a) < 3:
        return np.nan
    ra, rb = rankdata(a), rankdata(b)
    if ra.std() == 0 or rb.std() == 0:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def r2_lin(M, lam=np.array(LAMG)):
    """M [..., 13] -> R2 of the least-squares line over the last axis (nan where variance is zero)"""
    x = lam - lam.mean()
    y = M - M.mean(-1, keepdims=True)
    sxx = (x ** 2).sum()
    syy = (y ** 2).sum(-1)
    sxy = (y * x).sum(-1)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(syy > 1e-12, sxy ** 2 / (sxx * syy), np.nan)


def shape_index(M):
    d = M[..., -1] - M[..., 0]
    with np.errstate(invalid="ignore", divide="ignore"):
        si = ((M[..., 0] + M[..., -1]) / 2 - M[..., 6]) / d
    return np.where(d > 0, si, np.nan)


def lam_star(M):
    """first lambda with M >= 0 (linear interpolation); 0 if M(0) >= 0; 1.05 if M < 0 everywhere.  M [N, 13]"""
    out = np.full(M.shape[0], 1.05)
    for i, row in enumerate(M):
        if row[0] >= 0:
            out[i] = 0.0
            continue
        j = np.argmax(row >= 0) if (row >= 0).any() else -1
        if j <= 0:
            continue
        l0, l1, m0, m1 = LAMG[j - 1], LAMG[j], row[j - 1], row[j]
        out[i] = l0 + (l1 - l0) * (0 - m0) / (m1 - m0)
    return out


def tau_flip(lab):
    """lab [N, 13] bool (donor-language label).  tau = midpoint before the smallest grid lambda from which the label holds through 1; 0 if from the start; 1.05 if not at lambda = 1."""
    out = np.full(lab.shape[0], 1.05)
    for i, row in enumerate(lab):
        if not row[-1]:
            continue
        j = len(row) - 1
        while j > 0 and row[j - 1]:
            j -= 1
        out[i] = 0.0 if j == 0 else (LAMG[j - 1] + LAMG[j]) / 2
    return out


class Cells:
    """concatenated cells over directions with (dir, ctx, q) grid for the crossed bootstrap"""

    def __init__(self, dirs, ctxs, qs):
        self.dir = np.asarray(dirs)
        self.ctx = np.asarray(ctxs)
        self.q = np.asarray(qs)
        self.n = len(self.dir)
        self.groups = []
        for d in sorted(set(self.dir.tolist())):
            m = self.dir == d
            cs, qq = sorted(set(self.ctx[m].tolist())), sorted(set(self.q[m].tolist()))
            grid = -np.ones((len(cs), len(qq)), int)
            for i in np.where(m)[0]:
                grid[cs.index(self.ctx[i]), qq.index(self.q[i])] = i
            assert (grid >= 0).all(), "incomplete grid"
            self.groups.append(grid)
        self.nq = sorted(set(self.q.tolist())).__len__()
        self.nc = {d: len(set(self.ctx[self.dir == d].tolist())) for d in set(self.dir.tolist())}

    def boot(self, rng, B=NB):
        for _ in range(B):
            out = []
            for g in self.groups:
                cs = rng.integers(0, g.shape[0], g.shape[0])
                qs = rng.integers(0, g.shape[1], g.shape[1])
                out.append(g[cs][:, qs].ravel())
            yield np.concatenate(out)


def ci(vals):
    v = np.asarray([x for x in vals if np.isfinite(x)])
    return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if len(v) > 20 else [None, None]


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def bootstat(cells, fn, seed=38199, B=NB):
    """fn(idx) -> float or dict of floats; returns point estimate and CI (per key)"""
    p = fn(np.arange(cells.n))
    rng = np.random.default_rng(seed)
    bs = [fn(ii) for ii in cells.boot(rng, B)]
    if isinstance(p, dict):
        return {k: dict(est=round(float(p[k]), 4) if np.isfinite(p[k]) else None, ci=ci([b[k] for b in bs])) for k in p}
    return dict(est=round(float(p), 4) if np.isfinite(p) else None, ci=ci(bs))


def pos_class(r):
    lo, hi = r["ci"]
    if lo is None or r["est"] is None:
        return "NA"
    return "LINEAR" if lo >= 0.90 else ("CURVED" if hi < 0.90 else "BORDERLINE")


# =============================================================================================================== part A (shared by Qwen and Olmo)
def part_A(name, cells, M0, Mst, lab, M0F=None, M0tw=None, extra=None):
    """M0 [N,13] position-0 S readout, Mst {stream: [N,13,9]}, lab [N,13] bool donor-language label."""
    out = dict(name=name, n=cells.n)
    r2 = r2_lin(M0)
    out["R2_pos0"] = bootstat(cells, lambda ii: med(r2[ii]))
    out["R2_pos0_class"] = pos_class(out["R2_pos0"])
    out["R2_share_ge09"] = round(float(np.nanmean((r2 >= 0.9)[np.isfinite(r2)])), 3)
    si = shape_index(M0)
    out["SI_median"] = round(med(si), 3)
    ls, tau = lam_star(M0), tau_flip(lab)
    agree_c = (np.abs(ls - tau) <= 0.15).astype(float)

    def flipstat(ii):
        return dict(agreement=float(agree_c[ii].mean()), spearman=spearman(ls[ii], tau[ii]))
    out["flip"] = bootstat(cells, flipstat)
    f = out["flip"]
    out["flip_rule"] = bool(f["agreement"]["est"] is not None and f["agreement"]["est"] >= 0.70 and f["spearman"]["est"] is not None and f["spearman"]["est"] >= 0.5)
    out["median_lam_star_tau"] = [round(med(ls), 3), round(med(tau), 3)]
    out["n_never_cross"] = int((ls >= 1.05).sum())
    out["n_never_flip"] = int((tau >= 1.05).sum())
    # V0
    e0 = (M0[:, 0] < 0).astype(float)
    e1 = (M0[:, -1] > 0).astype(float)
    inter = [j for j, l in enumerate(LAMG) if 0 < l < 1]
    sg = ((M0[:, inter] > 0) == lab[:, inter]).mean(1)
    v0 = bootstat(cells, lambda ii: dict(host_neg_lam0=float(e0[ii].mean()), donor_pos_lam1=float(e1[ii].mean()), sign_vs_label=float(sg[ii].mean())))
    out["V0"] = v0
    out["V0_class"] = "VALID_READOUT" if (v0["host_neg_lam0"]["est"] >= 0.85 and v0["donor_pos_lam1"]["est"] >= 0.85 and v0["sign_vs_label"]["est"] >= 0.75) else "READOUT_INVALID"
    out["label_curve"] = [round(float(x), 3) for x in lab.mean(0)]
    out["M_mean_by_lam"] = [round(float(x), 2) for x in M0.mean(0)]
    out["M_median_by_lam"] = [round(float(x), 2) for x in np.median(M0, 0)]
    # comparison readouts
    for nm, Mx in (("F", M0F), ("twin", M0tw)):
        if Mx is None:
            continue
        rr = r2_lin(Mx)
        lsx = lam_star(Mx)
        ag = (np.abs(lsx - tau) <= 0.15).astype(float)
        out[f"cmp_{nm}"] = dict(R2_median=round(med(rr), 3), agreement=round(float(ag.mean()), 3), spearman=round(spearman(lsx, tau), 3),
                                host_neg_lam0=round(float((Mx[:, 0] < 0).mean()), 3), donor_pos_lam1=round(float((Mx[:, -1] > 0).mean()), 3),
                                sign_vs_label=round(float((((Mx[:, inter] > 0) == lab[:, inter]).mean())), 3))
    # per stream, per position
    pos = {}
    for st, A in Mst.items():
        rows = []
        for t in range(A.shape[2]):
            rt = r2_lin(A[:, :, t])
            b = bootstat(cells, lambda ii, rt=rt: med(rt[ii]), B=500)
            sg_t = float(((A[:, 6, t] > 0) == lab[:, 6]).mean())          # sign at lambda = 0.5 vs the label at lambda = 0.5
            rows.append(dict(pos=t, R2=b, cls=pos_class(b), sign_vs_label_lam50=round(sg_t, 3), M_lam0=round(float(A[:, 0, t].mean()), 2), M_lam1=round(float(A[:, -1, t].mean()), 2)))
        pos[st] = rows
    out["positions"] = pos
    if extra:
        out.update(extra)
    return out


def fmt_A(o):
    L = [f"== A: {o['name']}  n cells = {o['n']}"]
    L.append(f" V0 {o['V0_class']}: host M<0 at lam0 {o['V0']['host_neg_lam0']['est']} {o['V0']['host_neg_lam0']['ci']}, donor M>0 at lam1 {o['V0']['donor_pos_lam1']['est']} {o['V0']['donor_pos_lam1']['ci']}, sign vs label (interior) {o['V0']['sign_vs_label']['est']} {o['V0']['sign_vs_label']['ci']}")
    L.append(f" pos0 R2_lin median {o['R2_pos0']['est']} {o['R2_pos0']['ci']} -> {o['R2_pos0_class']}; share >= 0.9: {o['R2_share_ge09']}; SI median {o['SI_median']}")
    f = o["flip"]
    L.append(f" flip: agreement {f['agreement']['est']} {f['agreement']['ci']}  spearman {f['spearman']['est']} {f['spearman']['ci']}  rule {'HOLDS' if o['flip_rule'] else 'FAILS'}; median lam* / tau {o['median_lam_star_tau']}; never-cross {o['n_never_cross']}, never-flip {o['n_never_flip']}")
    L.append(f" label curve by lambda {o['label_curve']}")
    L.append(f" M mean by lambda {o['M_mean_by_lam']}")
    for nm in ("F", "twin"):
        if f"cmp_{nm}" in o:
            L.append(f" cmp {nm}: {o[f'cmp_{nm}']}")
    for st, rows in o["positions"].items():
        L.append(f" stream {st}: " + "  ".join(f"t{r['pos']}:{r['R2']['est']}{r['cls'][0]}" for r in rows))
        L.append(f"   sign@0.5 vs label: " + " ".join(str(r['sign_vs_label_lam50']) for r in rows) + " | M(lam0) " + " ".join(str(r['M_lam0']) for r in rows) + " | M(lam1) " + " ".join(str(r['M_lam1']) for r in rows))
    for k in ("ctl", "shr", "gates"):
        if k in o:
            L.append(f" {k}: {o[k]}")
    return "\n".join(L)


# =============================================================================================================== Qwen lambda part
def do_qlam(path):
    d = json.load(open(path))
    nq, nc = d["rows"]["nq"], d["rows"]["nc"]
    res = {}
    for X in ("inst", "en"):
        dirs, ctxs, qs = [], [], []
        M0, M0F, M0tw, lab = [], [], [], []
        Mst = {s: [] for s in ("own", "tfD", "tfH")}
        ctlM, ctl_lab, shrM, pers, ctl_share = [], [], [], [], []
        for dr in ("fr2de", "de2fr"):
            r = d["res"].get(dr)
            if r is None or f"ip_{X}_000" not in r:
                continue
            I, J = ("fr", "de") if dr == "fr2de" else ("de", "fr")
            D = I if X == "inst" else "en"
            N = len(r["h"])
            dirs += [dr] * N
            ctxs += [i // nq for i in range(N)]
            qs += [i % nq for i in range(N)]
            ll = [f"{int(round(l * 100)):03d}" for l in LAMG]
            M0.append(np.stack([M_of(np.array(r[f"rd_own_{X}_{x}"])[:, 0], D, J, "S") for x in ll], 1))
            M0F.append(np.stack([M_of(np.array(r[f"rd_own_{X}_{x}"])[:, 0], D, J, "F") for x in ll], 1))
            M0tw.append(np.stack([np.array(r[f"mg_{X}_{x}"], float) for x in ll], 1))
            lab.append(np.stack([np.array([lang_label4(t) == D for t in r[f"ip_{X}_{x}"]]) for x in ll], 1))
            for s in Mst:
                Mst[s].append(np.stack([M_of(np.array(r[f"rd_{s}_{X}_{x}"]), D, J, "S") for x in ll], 1))
            # controls and persistence
            ctlM.append(M_of(np.array(r[f"rd_ctl_{X}_050"])[:, 0], D, J, "S"))
            ctl_lab.append(np.array([lang_label4(t) == D for t in r[f"ctl_{X}_050"]]))
            pers.append(np.array([lang_label4(t) == D for t in r[f"ref_{X}_H"]]))
            if X == "inst":
                shrM.append(M_of(np.array(r["rd_shr_050"])[:, 0], D, J, "S"))
        if not dirs:
            continue
        M0, M0F, M0tw, lab = [np.concatenate(x) for x in (M0, M0F, M0tw, lab)]
        Mst = {s: np.concatenate(v) for s, v in Mst.items()}
        cells = Cells(dirs, ctxs, qs)
        ctl = dict(ctl_label_rate=round(float(np.concatenate(ctl_lab).mean()), 3), ctl_M_pos_share=round(float((np.concatenate(ctlM) > 0).mean()), 3), persistence_label_rate=round(float(np.concatenate(pers).mean()), 3))
        extra = dict(ctl=ctl)
        if shrM:
            extra["shr"] = dict(shr050_M_neg_share=round(float((np.concatenate(shrM) < 0).mean()), 3))
        gates_ok = ctl["ctl_label_rate"] >= 0.90 and ctl["persistence_label_rate"] >= 0.90
        extra["gates"] = "pass (ctl and persistence label rate >= 0.90)" if gates_ok else "UNINTERPRETABLE_GATE"
        res[X] = part_A(f"{Path(path).stem} donor {X} model {d['model'].split('/')[-1]} draw {d['draw']}", cells, M0, Mst, lab, M0F, M0tw, extra)
        res[X]["gates_ok"] = bool(gates_ok)
        res[X]["coverage_pos0_host_logmass_S"] = None
    return res


# =============================================================================================================== additivity helper
def additivity(cells, eff_sum, total, valid=None, label=""):
    """eff_sum, total [N]; rho = eff_sum / total on valid rows (total >= VALID)."""
    v = total >= VALID
    rho = np.where(v, eff_sum / np.where(v, total, 1), np.nan)

    def f(ii):
        return med(rho[ii])
    b = bootstat(cells, f, B=1000)
    lo, hi = b["ci"]
    nv = int(v.sum())
    if nv < 16:
        cls = "UNDERPOWERED"
    elif lo is None:
        cls = "NA"
    elif hi < 0.75:
        cls = "SUPERADDITIVE"
    elif lo > 1.25:
        cls = "REDUNDANT"
    elif lo >= 0.75 and hi <= 1.25:
        cls = "ADDITIVE"
    else:
        cls = "MIXED"
    return dict(rho=b, cls=cls, n_valid=nv, valid_share=round(nv / len(total), 3), interaction_share=None if b["est"] is None else round(1 - b["est"], 3))


# =============================================================================================================== Olmo
def do_olmo(path):
    d = json.load(open(path))
    U = d["units"]
    names = U[0]["row_names"]
    arm_names = U[0]["arm_names"]
    topics = sorted(set(u["topic"] for u in U))
    dirs = [u["hl"] + "2" + u["dl"] for u in U]
    ctxs = [topics.index(u["topic"]) for u in U]
    qs = [u["q"] for u in U]
    cells = Cells(dirs, ctxs, qs)
    li = {n: i for i, n in enumerate(names)}
    lam_rows = [li[f"lam{int(round(l * 100)):03d}"] for l in LAMG]
    M0, M0F, lab = [], [], []
    Mst = {s: [] for s in ("own", "tfD", "tfH")}
    ctlM, ctlL, shrM, pers = [], [], [], []
    for u in U:
        D, H = u["dl"], u["hl"]
        own = np.array(u["rd_own"])
        M0.append(M_of(own[lam_rows, 0], D, H, "S"))
        M0F.append(M_of(own[lam_rows, 0], D, H, "F"))
        lab.append(np.array([u["label_rows"][i] == D for i in lam_rows]))
        for s in Mst:
            Mst[s].append(M_of(np.array(u["rd_" + s])[lam_rows], D, H, "S"))          # [13, 9]
        ctlM.append(M_of(own[li["ctrl050"], 0], D, H, "S"))
        ctlL.append(u["label_rows"][li["ctrl050"]] == D)
        shrM.append(M_of(own[li["shr050"], 0], D, H, "S"))
        pers.append(u["label_donor"] == D)
    M0, M0F, lab = np.array(M0), np.array(M0F), np.array(lab)
    Mst = {s: np.array(v) for s, v in Mst.items()}
    extra = dict(ctl=dict(ctrl050_label_donor_lang_rate=round(float(np.mean(ctlL)), 3), ctrl050_M_pos_share=round(float((np.array(ctlM) > 0).mean()), 3), persistence_label_rate=round(float(np.mean(pers)), 3),
                          host_label_rate=round(float(np.mean([u["label_host"] == u["hl"] for u in U])), 3)),
                 shr=dict(shr050_M_neg_share=round(float((np.array(shrM) < 0).mean()), 3)))
    gates_ok = extra["ctl"]["ctrl050_label_donor_lang_rate"] <= 0.10 and extra["ctl"]["persistence_label_rate"] >= 0.80
    extra["gates"] = "pass (same-language control keeps host language <= 0.10 donor rate; donor persistence >= 0.80, Addendum 1)" if gates_ok else "UNINTERPRETABLE_GATE"
    A = part_A(f"{Path(path).stem} Olmo draw {d['draw']}", cells, M0, Mst, lab, M0F, None, extra)
    A["gates_ok"] = bool(gates_ok)
    # additivity from arms (own at position 0; tfD / tfH positions 0..8)
    ai = {n: i for i, n in enumerate(arm_names)}
    L_idx = [ai[f"L{i}"] for i in range(24)]
    B = {}
    for st in ("tfD", "tfH"):
        rows = []
        for t in range(NT + 1):
            tot, ssum = [], []
            for u in U:
                Mx = M_of(np.array(u["arm_" + st])[:, t], u["dl"], u["hl"], "S")
                tot.append(Mx[ai["full"]] - Mx[ai["host"]])
                ssum.append(sum(Mx[i] - Mx[ai["host"]] for i in L_idx))
            r = additivity(cells, np.array(ssum), np.array(tot))
            r["pos"] = t
            rows.append(r)
        B[st] = rows
    # blocks and label arms
    blk = {}
    for nm in ("host", "full", "b1", "b2", "b3", "b23"):
        rate = np.array([u["arm_label"][ai[nm]] == u["dl"] for u in U], float)
        M_ = np.array([M_of(np.array(u["arm_own"])[ai[nm], 0], u["dl"], u["hl"], "S") for u in U])
        blk[nm] = dict(label_rate=round(float(rate.mean()), 3), M_median=round(med(M_), 2))
    return dict(A=A, B=B, blocks=blk, model="Olmo-Hybrid-7B", draw=d["draw"])


# =============================================================================================================== IG part (Qwen)
def load_ig(bases):
    """bases: BASE prefixes; returns concatenated arrays + label texts"""
    parts = []
    for base in bases:
        for dr in ("fr2de", "de2fr"):
            f = Path(f"{base}_{dr}_inst.npz")
            mf = Path(f"{base}_meta_{dr}.json")
            if not mf.exists():
                mf = Path(f"{base}.json")           # pilot mode writes the meta next to the base path
            if f.exists() and mf.exists():
                z = dict(np.load(f))
                meta = json.load(open(mf))
                parts.append((dr, z, meta))
    return parts


def do_ig(bases):
    parts = load_ig(bases)
    if not parts:
        raise SystemExit("no IG files")
    keys = [k for k in parts[0][1] if not k.startswith("t_")]
    Z = {k: np.concatenate([p[1][k] for p in parts], 0) for k in keys}
    dirs = sum([[p[0]] * len(p[1]["m_lam"]) for p in parts], [])
    ctxs, qs = Z["ctx_idx"].tolist(), Z["q_idx"].tolist()
    cells = Cells(dirs, ctxs, qs)
    meta = parts[0][2]
    simp = np.array(meta["simpson"])
    out = dict(model=meta["model"], split=meta["split"], n=cells.n)
    host, full = Z["a_host"], Z["a_full"]
    dm = full - host
    valid = dm >= VALID
    out["valid_rows"] = dict(n=int(valid.sum()), share=round(float(valid.mean()), 3))
    # completeness
    ml = Z["m_lam"]
    ig_tot = (simp[None, :, None, None] * Z["gd"]).sum((1, 2, 3))
    dmt = ml[:, -1] - ml[:, 0]
    rel = np.abs(ig_tot - dmt) / np.maximum(np.abs(dmt), 1e-6)
    out["completeness"] = dict(median_rel_err=round(med(rel[valid]), 4), share_le_005=round(float((rel[valid] <= 0.05).mean()), 3), share_le_015=round(float((rel[valid] <= 0.15).mean()), 3))
    cm = out["completeness"]
    out["completeness"]["class"] = "COMPLETE" if (cm["median_rel_err"] <= 0.05 and cm["share_le_015"] >= 0.80) else ("APPROX" if cm["median_rel_err"] <= 0.15 else "NOT_COMPLETE")
    # additivity at position 0 (S and F) and positions 0..8 (tfD, tfH)
    eff = Z["effL"]
    out["additivity_pos0_S"] = additivity(cells, eff.sum(1), dm)
    if "F_effL" in Z:
        dF = Z["F_full"] - Z["F_host"]
        out["additivity_pos0_F"] = additivity(cells, Z["F_effL"].sum(1), dF)
    pos = Z.get("pos_arm")
    if pos is not None:
        # donor / host languages per row come from the direction: inst donor, fr2de -> D = fr, H = de
        Dl = np.array([("fr" if d == "fr2de" else "de") for d in dirs])
        Hl = np.array([("de" if d == "fr2de" else "fr") for d in dirs])
        B = {}
        for si, st in enumerate(("tfD", "tfH")):
            rows = []
            for t in range(NT + 1):
                Mt = np.stack([[pos[i, a, si, t, col("S", Dl[i])] - pos[i, a, si, t, col("S", Hl[i])] for a in range(pos.shape[1])] for i in range(pos.shape[0])])      # [N, 26]
                tot = Mt[:, 1] - Mt[:, 0]
                ssum = (Mt[:, 2:] - Mt[:, :1]).sum(1)
                r = additivity(cells, ssum, tot)
                r["pos"] = t
                rows.append(r)
            B[st] = rows
        out["additivity_positions"] = B
    # recoveries
    arms = sorted(k[2:] for k in Z if k.startswith("a_") and k not in ("a_host", "a_full"))
    Rv = {nm: np.where(valid, (Z["a_" + nm] - host) / np.where(valid, dm, 1), np.nan) for nm in arms}
    out["recovery"] = {nm: bootstat(cells, lambda ii, v=v: med(v[ii]), B=500) for nm, v in Rv.items() if nm.startswith(("H154", "H38", "L8", "blk"))}

    def contrast(a, bnames):
        base = np.nanmean(np.stack([Rv[b] for b in bnames], 0), 0) if isinstance(bnames, list) else Rv[bnames]
        diff = Rv[a] - base
        return bootstat(cells, lambda ii: med(diff[ii]), B=1000)
    C = {}
    for pref, a_ in (("H154", "H154_ig"), ("L8", "L8_ig")):
        C[f"{pref}_ig-rnd"] = contrast(a_, [f"{pref}_rndA", f"{pref}_rndB"])
        C[f"{pref}_ig-rrd"] = contrast(a_, [f"{pref}_rrdA", f"{pref}_rrdB"])
        C[f"{pref}_ig-norm"] = contrast(a_, f"{pref}_norm") if f"{pref}_norm" in Rv else None
        C[f"{pref}_ig-g0"] = contrast(a_, f"{pref}_g0") if f"{pref}_g0" in Rv else None
        C[f"{pref}_ig-orc"] = contrast(a_, f"{pref}_orc") if f"{pref}_orc" in Rv else None
    C["H154_ig-slow"] = contrast("H154_ig", "H154_slow") if "H154_slow" in Rv else None
    out["contrasts"] = C

    def vclass(ctrl):
        DH, DL = C[f"H154_ig-{ctrl}"], C[f"L8_ig-{ctrl}"]
        OH, OL = C["H154_ig-orc"], C["L8_ig-orc"]
        if None in (DH["ci"][0], DL["ci"][0]):
            return "NA"
        if DH["ci"][0] > 0.10 and DL["ci"][0] > 0.10 and OH["est"] >= -0.10 and OL["est"] >= -0.10:
            return "GRADIENT_REPLACES_SWEEP"
        if DH["ci"][0] > 0 and DL["ci"][0] > 0:
            return "GRADIENT_BEATS_RANDOM"
        return "GRADIENT_NOT_BETTER"
    rank = {"GRADIENT_NOT_BETTER": 0, "GRADIENT_BEATS_RANDOM": 1, "GRADIENT_REPLACES_SWEEP": 2, "NA": -1}
    cl = {c: vclass(c) for c in ("rnd", "rrd")}
    out["V4_by_control"] = cl
    out["V4_cell_class"] = min(cl.values(), key=lambda x: rank[x])
    # matching errors
    out["matching_err_median"] = {k[4:]: round(float(np.median(Z[k])), 4) for k in Z if k.startswith("err_")}
    # layer ranking (single-layer effect vs IG layer sum, host gradient, norm), per row Spearman
    IGs = (simp[None, :, None, None] * Z["gd"]).sum(1).sum(-1)
    G0 = Z["gd"][:, 0].sum(-1)
    NRM = np.sqrt((Z["dnorm"] ** 2).sum(-1))
    lr = {}
    for nm, sc in (("IG", IGs), ("g0", G0), ("norm", NRM)):
        sp = np.array([spearman(eff[i], sc[i]) for i in range(len(eff))])
        lr[nm] = bootstat(cells, lambda ii, sp=sp: med(sp[ii]), B=500)
    out["layer_ranking_spearman"] = lr
    # label arms
    texts = {}
    for dr, z, mt in parts:
        for k, v in mt["label_texts"].items():
            dd, don, arm = k.split("|")
            texts.setdefault(arm, {}).setdefault(dr, []).extend(v)
    if texts:
        order = {dr: [i for i, d in enumerate(dirs) if d == dr] for dr in set(dirs)}
        rate = {}
        for arm, byd in texts.items():
            vec = np.full(cells.n, np.nan)
            for dr, tx in byd.items():
                D = "fr" if dr == "fr2de" else "de"
                if len(tx) != len(order.get(dr, [])):
                    continue
                for i, t in zip(order[dr], tx):
                    vec[i] = float(lang_label4(t) == D) if arm != "host_own" else float(lang_label4(t) == ("de" if dr == "fr2de" else "fr"))
            rate[arm] = vec
        out["label_rates"] = {arm: round(float(np.nanmean(v)), 3) for arm, v in rate.items()}

        def lcon(a, b):
            if a not in rate or b not in rate:
                return None
            dv = rate[a] - rate[b]
            return bootstat(cells, lambda ii: float(np.nanmean(dv[ii])), B=1000)
        LC = {}
        for a_, b_ in (("H154_ig", "H154_rndA"), ("H154_ig", "H154_rrdA"), ("L8_ig", "L8_rndA"), ("L8_ig", "L8_rrdA"), ("H38_ig", "H38_rndA"), ("H38_ig", "H38_rrdA"), ("H154_ig", "H154_norm"), ("H154_ig", "H154_slow")):
            LC[f"{a_}-{b_}"] = lcon(a_, b_)
        out["label_contrasts"] = LC
        c1, c2 = LC.get("H154_ig-H154_rndA"), LC.get("H154_ig-H154_rrdA")
        ok = c1 and c2 and c1["ci"][0] is not None and c2["ci"][0] is not None and c1["ci"][0] > 0.10 and c2["ci"][0] > 0.10 and out["label_rates"].get("H154_ig", 0) >= 0.5
        out["LABEL_CONFIRMED"] = bool(ok)
    return out


# =============================================================================================================== report
def txt_additivity(nm, r):
    return f" {nm}: rho {r['rho']['est']} {r['rho']['ci']} -> {r['cls']} (valid {r['n_valid']}, {r['valid_share']}); interaction share {r['interaction_share']}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["qlam", "olmo", "ig"])
    ap.add_argument("files", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    lines, J = [], {}
    if a.cmd == "qlam":
        for f in a.files:
            r = do_qlam(f)
            J[Path(f).stem] = r
            for X, o in r.items():
                lines.append(fmt_A(o))
    elif a.cmd == "olmo":
        for f in a.files:
            r = do_olmo(f)
            J[Path(f).stem] = r
            lines.append(fmt_A(r["A"]))
            for st in ("tfD", "tfH"):
                for row in r["B"][st]:
                    lines.append(txt_additivity(f"additivity {st} pos {row['pos']}", row))
            lines.append(f" blocks: {r['blocks']}")
    else:
        o = do_ig(a.files)
        J["ig"] = o
        lines.append(f"== IG {o['model']} {o['split']} n={o['n']} valid {o['valid_rows']}")
        lines.append(f" completeness {o['completeness']}")
        lines.append(txt_additivity("additivity pos0 S", o["additivity_pos0_S"]))
        if "additivity_pos0_F" in o:
            lines.append(txt_additivity("additivity pos0 F", o["additivity_pos0_F"]))
        for st, rows in o.get("additivity_positions", {}).items():
            for row in rows:
                lines.append(txt_additivity(f"additivity {st} pos {row['pos']}", row))
        lines.append(f" layer ranking spearman {o['layer_ranking_spearman']}")
        lines.append(f" recovery {json.dumps(o['recovery'])}")
        for k, v in o["contrasts"].items():
            lines.append(f" contrast {k}: {v}")
        lines.append(f" V4 by control {o['V4_by_control']} -> cell class {o['V4_cell_class']}; matching err median {o['matching_err_median']}")
        if "label_rates" in o:
            lines.append(f" label rates {o['label_rates']}")
            for k, v in o["label_contrasts"].items():
                lines.append(f" label contrast {k}: {v}")
            lines.append(f" LABEL_CONFIRMED {o['LABEL_CONFIRMED']}")
    txt = "\n".join(lines)
    print(txt)
    Path(a.out + ".json").write_text(json.dumps(J, default=lambda x: None if isinstance(x, float) and not np.isfinite(x) else str(x)))
    Path(a.out + ".txt").write_text(txt)


if __name__ == "__main__":
    main()
