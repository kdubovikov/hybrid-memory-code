"""ZJ5 analysis (CPU, numpy only).  Registration: [record ZJ5, not released].  Written before any scored output.
usage: experiments/identities/edit_identity/analyze.py --dir results/edit_identity --draw d1|d2 [--tag fla|torch] [--arch g13,olmo]   -> prints verdict lines and writes DIR/an_{draw}.json
Reads  {dir}/{draw}_i_{lang,list}.npz + {draw}_meta.json (part i), {dir}/{draw}_ii_{lang,list}.npz (part ii), {dir}/arch_{tag}_{draw}.npz (part iv).
All CIs: 95 % percentile bootstrap, 2,000 resamples over prompts, seed 37599."""
import argparse, json
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--dir", default="results/edit_identity")
ap.add_argument("--draw", required=True)
ap.add_argument("--arch", default="")
ap.add_argument("--parts", default="i,ii,iv")
a = ap.parse_args()
D = Path(a.dir)
RNG = np.random.default_rng(37599)
NB = 2000
OUT = {}


def spear(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 4:
        return np.nan
    def avg_rank(v):
        u, inv, cnt = np.unique(v, return_inverse=True, return_counts=True)
        cs = np.cumsum(cnt)
        return (((cs - cnt) + (cs - 1)) / 2.0)[inv]
    rx, ry = avg_rank(x[ok]), avg_rank(y[ok])
    if rx.std() == 0 or ry.std() == 0:
        return np.nan
    return float(np.corrcoef(rx, ry)[0, 1])


def pct(x, q):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.percentile(x, q)) if len(x) else np.nan


def med(x):
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(np.median(x)) if len(x) else np.nan


def boot(fn, n, nb=NB):
    """fn(idx array of prompts) -> scalar; returns (point, lo, hi)"""
    pt = fn(np.arange(n))
    bs = [fn(RNG.integers(0, n, n)) for _ in range(nb)]
    bs = [b for b in bs if np.isfinite(b)]
    return (pt, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))) if bs else (pt, np.nan, np.nan)


def fmt(t):
    return f"{t[0]:.3g} [{t[1]:.3g}, {t[2]:.3g}]"


def say(key, s, val=None):
    print(f"[{key}] {s}", flush=True)
    OUT.setdefault("lines", []).append(f"[{key}] {s}")
    if val is not None:
        OUT[key] = val


VN = ["swap1", "swap.1", "swap.5", "rand", "scale2", "scale.5"]
GROUPS = {"L0-7": range(0, 8), "L8-15": range(8, 16), "L16-23": range(16, 24)}


# ------------------------------------------------------------------------------------------------------------------ part i
def part_i():
    meta = json.load(open(D / f"{a.draw}_meta.json"))
    pooled = {}
    for setup in ("lang", "list"):
        f = D / f"{a.draw}_i_{setup}.npz"
        if not f.exists():
            continue
        Z = np.load(f)
        mi = meta["i"][setup]
        n = len(mi)
        valid = np.array([r["valid"] for r in mi])
        say(f"i.{setup}.n", f"{setup}: {n} prompts, margin-valid (donor token != host token) {int(valid.sum())}", dict(n=n, valid=int(valid.sum())))
        par = Z["par"]                                                  # [n,NL]
        tol = max(1e-3, 2 * med(par))
        say(f"i.{setup}.parity", f"replay vs kernel (host) rel L2: median {med(par):.2e}, p95 {pct(par, 95):.2e}, max {np.nanmax(par):.2e}  -> tolerance tol = max(1e-3, 2 x median) = {tol:.2e}", dict(par_med=med(par), tol=tol))
        # identity gates
        g = dict(null_o=float(np.nanmax(Z["null_o"])), null_dm=float(np.nanmax(np.abs(Z["null_dm"]))), idn=float(np.nanmax(Z["idn"])), ypar_med=med(Z["ypar"]))
        gate = g["null_o"] <= 1e-6 and g["null_dm"] <= 1e-4 and g["idn"] <= 1e-5 and g["ypar_med"] <= tol
        say(f"i.{setup}.V4", f"identity gates null_o {g['null_o']:.2e} (<=1e-6), null_dm {g['null_dm']:.2e} (<=1e-4), input identity {g['idn']:.2e} (<=1e-5), module-output replay {g['ypar_med']:.2e} (<=tol): " + ("PASS" if gate else "FAIL (job void)"), dict(gate=bool(gate), **g))
        # V1 / V2 / V3 by variant
        big = Z["rel_edit"] >= 0.01                                     # [n,V,NL]
        for vi, vn in enumerate(VN):
            m1 = big[:, vi]
            ea, ek, eab, ey = (Z[k][:, vi][m1] for k in ("e_alg", "e_ker", "e_kabs", "e_y"))
            cls1 = "EXACT_ALGEBRA" if (med(ea) <= 1e-4 and pct(ea, 99) <= 1e-3) else "NOT_EXACT_ALGEBRA"
            cls2 = "EXACT_WITHIN_KERNEL_NOISE" if (med(eab) <= tol and pct(eab, 95) <= 3 * tol) else "NOT_WITHIN_TOLERANCE"
            cls3 = "OUTPUT_WITHIN_TOLERANCE" if med(ey) <= tol else "OUTPUT_NOT_WITHIN_TOLERANCE"
            say(f"i.{setup}.{vn}", f"{vn}: cells {int(m1.sum())} (rel edit >= 0.01);  e_alg med {med(ea):.2e} p99 {pct(ea, 99):.2e} -> {cls1};  e_kabs med {med(eab):.2e} p95 {pct(eab, 95):.2e} (tol {tol:.1e}) -> {cls2};  "
                f"e_ker (rel. to the edit) med {med(ek):.2e};  e_y med {med(ey):.2e} -> {cls3}",
                dict(cells=int(m1.sum()), e_alg_med=med(ea), e_alg_p99=pct(ea, 99), e_kabs_med=med(eab), e_kabs_p95=pct(eab, 95), e_ker_med=med(ek), e_y_med=med(ey), V1=cls1, V2=cls2, V3=cls3))
        # error profile by tail position (swap1)
        pt_ = np.nanmedian(Z["e_kabs_t"][:, 0], axis=(0, 1))
        say(f"i.{setup}.t_profile", "median e_kabs by tail position (swap1): " + " ".join(f"{x:.1e}" for x in pt_[[0, 1, 3, 7, 11, 15, 23]]))
        # per layer median e_kabs (swap1) for the record
        say(f"i.{setup}.by_layer", "median e_kabs by linear layer (swap1): " + " ".join(f"{x:.0e}" for x in np.nanmedian(Z["e_kabs"][:, 0], axis=0)))
        # V5 downstream
        dm = Z["dm"]                                                    # [n,V,NL]
        a1 = dm[:, 0]
        preds = {"direct_path": Z["dm_dir"][:, 0], "lin_eps.1": 10 * dm[:, 1], "lin_eps.5": 2 * dm[:, 2]}
        res5 = {}
        for pn, pv in preds.items():
            cells = valid[:, None] & (np.abs(a1) >= 0.05)
            sp = lambda idx, pv=pv: spear(pv[idx][valid[idx][:, None] & (np.abs(a1[idx]) >= 0.05)], a1[idx][valid[idx][:, None] & (np.abs(a1[idx]) >= 0.05)])  # noqa: E731
            relerr = lambda idx, pv=pv: med(np.abs(pv[idx] - a1[idx])[valid[idx][:, None] & (np.abs(a1[idx]) >= 0.05)] / np.abs(a1[idx])[valid[idx][:, None] & (np.abs(a1[idx]) >= 0.05)])  # noqa: E731
            res5[pn] = dict(cells=int(cells.sum()), spearman=boot(sp, n, 500), relerr=boot(relerr, n, 500))
            say(f"i.{setup}.V5.{pn}", f"{pn}: cells {int(cells.sum())} (|dm| >= 0.05, margin-valid prompts); Spearman(pred, actual) {fmt(res5[pn]['spearman'])}; median |pred - actual| / |actual| {fmt(res5[pn]['relerr'])}")
        sp1 = res5["lin_eps.1"]["spearman"][0]; re1 = res5["lin_eps.1"]["relerr"][0]
        cls5 = "FIRST_ORDER_USABLE" if (sp1 >= 0.9 and re1 <= 0.25) else ("FIRST_ORDER_PARTIAL" if sp1 >= 0.7 else "FIRST_ORDER_FAILS")
        say(f"i.{setup}.V5", f"first-order (eps 0.1 slope x 10) downstream predictor: {cls5}", dict(res5={k: dict(spearman=v['spearman'], relerr=v['relerr'], cells=v['cells']) for k, v in res5.items()}, cls=cls5))
        for gn, gr in GROUPS.items():
            idxl = list(gr)
            c = valid[:, None] & (np.abs(a1[:, idxl]) >= 0.05)
            s_ = spear(preds["direct_path"][:, idxl][c], a1[:, idxl][c])
            s2_ = spear(preds["lin_eps.1"][:, idxl][c], a1[:, idxl][c])
            say(f"i.{setup}.V5.group.{gn}", f"layers {gn}: cells {int(c.sum())}; Spearman direct-path {s_:.2f}, first-order {s2_:.2f}; median |dm| {med(np.abs(a1[:, idxl][c])):.2f}", dict(direct=s_, first=s2_, cells=int(c.sum())))
        # additivity
        add = []
        for j, e in enumerate((1.0, 0.5, 0.1)):
            sums = dm[:, [0, 2, 1][j]].sum(-1)                         # sum over layers of single-layer effects (eps = 1, .5, .1)
            allr = Z["dm_joint"][:, j]
            okp = valid & (np.abs(allr) >= 0.05)
            ratio = sums[okp] / allr[okp]
            add.append(dict(eps=e, n=int(okp.sum()), ratio_med=med(ratio), abs_dev_med=med(np.abs(ratio - 1)), spearman=spear(sums[okp], allr[okp])))
            say(f"i.{setup}.V5.additivity.eps{e}", f"eps {e}: prompts {int(okp.sum())}; sum of single-layer dm / all-layer dm median {med(ratio):.2f} (median |ratio - 1| {med(np.abs(ratio - 1)):.2f}); Spearman across prompts {spear(sums[okp], allr[okp]):.2f}")
        say(f"i.{setup}.V5.add", "ADDITIVE" if add[0]["abs_dev_med"] <= 0.25 else "NOT_ADDITIVE", dict(add=add))
        # dose linearity
        d1_ = dm[:, 0]; d5_ = dm[:, 2]; d01_ = dm[:, 1]
        c = valid[:, None] & (np.abs(d1_) >= 0.05)
        say(f"i.{setup}.dose", f"dose: median dm(eps=.5)/dm(eps=1) {med((d5_ / d1_)[c]):.2f} (linear = .5); median 10 dm(eps=.1)/dm(1) {med((10 * d01_ / d1_)[c]):.2f} (linear = 1); margin at host {med(Z['m_host']):.2f}")
        # V6 direction-only
        ck, rk = Z["cos_k"], Z["rel_k"]                                 # [n,2,NL,H]
        for ki, kn in enumerate(("kappa=2", "kappa=.5")):
            say(f"i.{setup}.V6.{kn}", f"{kn}: head output cosine (post-norm, same read, state rescaled) median {med(ck[:, ki]):.4f}, share >= 0.99: {np.nanmean(ck[:, ki] >= 0.99):.2f}; relative change median {med(rk[:, ki]):.3f}; pre-norm cosine median {med(Z['cos_pre_k'][:, ki]):.4f}")
        holds = med(ck[:, 0]) >= 0.99 and med(ck[:, 1]) >= 0.99
        r2 = Z["rms2"]
        share_eps = float(np.nanmean(r2 < 100))
        crm = med(Z["cr"])
        say(f"i.{setup}.V6", f"direction-only claim at the read: {'CLAIM_HOLDS_AT_READ' if holds else 'FAILS_AS_STATED'}; eps in the gated norm: median mean(o^2)/eps {med(r2):.3g}, share of heads with ratio < 100: {share_eps:.3f} -> {'EPS_NEGLIGIBLE' if share_eps < 0.05 else 'EPS_AFFECTED'}; median ||c||/||s_h|| (own write over old content) {crm:.3f}", dict(holds=bool(holds), eps_share=share_eps, cr_med=crm))
        # V7 read balance
        rho, lam = Z["rho"], Z["lam_ang"]
        ls = 1.0 / (1.0 + rho)
        lo = 1.0 / (1.0 + Z["rho_o"])
        okh = np.isfinite(ls) & np.isfinite(lam) & (lam > -2) & (lam < 3)
        pr = lambda idx, ls=ls: spear(ls[idx][okh[idx]], lam[idx][okh[idx]])  # noqa: E731
        d_star = lambda idx: med(np.abs(ls[idx] - lam[idx])[okh[idx]])  # noqa: E731
        d_half = lambda idx: med(np.abs(0.5 - lam[idx])[okh[idx]])  # noqa: E731
        d_o = lambda idx: med(np.abs(lo[idx] - lam[idx])[okh[idx]])  # noqa: E731
        t1, t2, t3, t4 = boot(pr, n, 300), boot(d_star, n, 300), boot(d_half, n, 300), boot(d_o, n, 300)
        trk = (t1[0] >= 0.5) and (t2[0] <= 0.10) and (t2[0] <= t3[0] - 0.02)
        say(f"i.{setup}.V7", f"read balance (heads {int(okh.sum())}): Spearman(lambda*, lambda_ang) {fmt(t1)}; median |lambda* - lambda_ang| {fmt(t2)} vs |0.5 - lambda_ang| {fmt(t3)}; output-norm variant |1/(1+rho_o) - lambda_ang| {fmt(t4)} -> {'LAMSTAR_TRACKS' if trk else 'LAMSTAR_DOES_NOT_TRACK'}; "
            f"median rho {med(rho):.3g}, median lambda* {med(ls):.3f}, median lambda_ang {med(lam[okh]):.3f}, per-prompt median-of-head rho median {med(np.nanmedian(rho.reshape(n, -1), axis=1)):.3g}",
            dict(spearman=t1, dstar=t2, dhalf=t3, do=t4, cls="LAMSTAR_TRACKS" if trk else "LAMSTAR_DOES_NOT_TRACK", rho_med=med(rho), lam_star_med=med(ls), lam_ang_med=med(lam[okh])))
        # Addendum 1 (descriptive, no verdict): lam_ang is, wherever it is well conditioned, the identity 1 / (1 + rho_o) (angular bisector of two vectors = norm balance of the FULL read); the
        # exact balance point is therefore lam_o = 1 / (1 + ||o_d|| / ||o_h||) and the review's lambda* = 1 / (1 + rho) with the state-only ratio is an approximation of it.  All heads (no conditioning problem):
        fin = np.isfinite(ls) & np.isfinite(lo)
        far = fin & (np.abs(rho - 1) > 0.3)
        better = float(np.mean((np.abs(ls - lo) < np.abs(0.5 - lo))[far])) if far.sum() else np.nan
        bad_ang = float(np.mean(np.abs(lam - lo)[okh] > 1e-3))
        say(f"i.{setup}.V7.lam_o", f"(descriptive, Addendum 1) vs the exact lam_o = 1/(1 + rho_o): Spearman(lambda*, lam_o) {spear(ls[fin], lo[fin]):.3f}, median |lambda* - lam_o| {med(np.abs(ls - lo)[fin]):.4f} vs median |0.5 - lam_o| {med(np.abs(0.5 - lo)[fin]):.4f}; "
            f"heads with |rho - 1| > 0.3: {int(far.sum())} of {int(fin.sum())}, lambda* closer to lam_o than 0.5 is in {better:.2f} of them; share of heads where lam_ang deviates from lam_o by > 1e-3 (ill-conditioned, parallel reads): {bad_ang:.3f}",
            dict(far=int(far.sum()), better=better, bad_ang=bad_ang))
        pooled[setup] = dict(ea=Z["e_alg"][big], eab=Z["e_kabs"][big])
    # setup-pooled V1 / V2 (swap1 + rand are the registered variants)
    return pooled


# ------------------------------------------------------------------------------------------------------------------ part ii
def part_ii():
    meta = json.load(open(D / f"{a.draw}_meta.json"))
    SN = ["A1", "A3", "B1", "B2", "B3"]
    for setup in ("lang", "list"):
        f = D / f"{a.draw}_ii_{setup}.npz"
        if not f.exists():
            continue
        Z = np.load(f)
        mi = meta["ii"][setup]
        n_all, n_ok = len(mi), sum(1 for r in mi if r["store_idx"] is not None)
        say(f"ii.{setup}.n", f"{setup}: {n_all} prompts run, {n_ok} margin-valid (donor token != host token)")
        layers = sorted({int(k.split("_L")[1].split("_")[0]) for k in Z.files})
        n = n_ok
        par_tol = 0.012                                                  # replaced below by the registered rule when the part-i parity floor is available
        try:
            pz = np.load(D / f"{a.draw}_i_{setup}.npz")["par"]
            par_tol = max(1e-3, 2 * med(pz))
        except Exception:
            pass
        P = {}
        for pi in range(n):
            P[pi] = {l: {k: Z[f"p{pi}_L{l}_{k}"] for k in ("pos", "isr", "sc", "dm", "act_eff", "e_del", "e_del_abs")} for l in layers}
        # R1: closed-form deletion effect on the read
        eda = np.concatenate([P[pi][l]["e_del_abs"] for pi in range(n) for l in layers])
        edr = np.concatenate([P[pi][l]["e_del"][P[pi][l]["act_eff"] > 0] for pi in range(n) for l in layers])
        r1 = "DELETION_FORM_WITHIN_TOLERANCE" if (med(eda) <= par_tol and pct(eda, 95) <= 3 * par_tol) else "DELETION_FORM_NOT_WITHIN_TOLERANCE"
        say(f"ii.{setup}.R1", f"closed-form deletion effect on the read vs kernel: |err|/||o_host|| median {med(eda):.2e}, p95 {pct(eda, 95):.2e} (tol {par_tol:.1e}); relative to the effect median {med(edr):.2e} -> {r1}", dict(cls=r1, e_abs_med=med(eda), e_abs_p95=pct(eda, 95)))

        def per_prompt(pi, l, s, tgt, kind):
            d = P[pi][l]
            r = d["isr"]
            y = np.abs(d["dm"]) if tgt == "dm" else d["act_eff"]
            if kind == "rho":
                return spear(d["sc"][s][r], y[r])
            top = np.argsort(-d["sc"][s])[:8]
            return float(np.mean(y[top]) / max(np.mean(y[r]), 1e-12))
        for tgt, tn in (("dm", "margin |dm|"), ("act", "read effect")):
            for kind, kn in (("rho", "Spearman"), ("lift", "lift@8")):
                tab = {}
                for s, sn in enumerate(SN):
                    arr = np.array([[per_prompt(pi, l, s, tgt, kind) for l in layers] for pi in range(n)])      # [n,layers]
                    tab[sn] = arr
                for sn in SN:
                    fn_ = lambda idx, sn=sn: med(tab[sn][idx])  # noqa: E731
                    bt = boot(fn_, n, 500)
                    bl = [med(tab[sn][:, j]) for j in range(len(layers))]
                    say(f"ii.{setup}.{tgt}.{kind}.{sn}", f"{kn} of score {sn} vs {tn} (pooled over layers {layers}, prompts {n}): median {fmt(bt)}; by layer " + " ".join(f"{x:.2f}" for x in bl), dict(median=bt, by_layer=bl))
                if tgt == "dm" and kind == "rho":
                    res = {}
                    for bn in ("B1", "B2", "B3"):
                        fn_ = lambda idx, bn=bn: med(tab["A1"][idx] - tab[bn][idx])  # noqa: E731
                        res[bn] = boot(fn_, n, 1000)
                    holds = all(v[1] > 0 for v in res.values())
                    say(f"ii.{setup}.R2", f"effective attention A1 minus baselines (paired, Spearman vs |dm|): " + "; ".join(f"A1-{k} {fmt(v)}" for k, v in res.items()) + f" -> {'A1_BEATS_BASELINES' if holds else 'A1_DOES_NOT_BEAT_ALL_BASELINES'}", dict(res=res, cls="A1_BEATS_BASELINES" if holds else "A1_DOES_NOT_BEAT_ALL_BASELINES"))
                    a1 = boot(lambda idx: med(tab["A1"][idx]), n, 1000)
                    say(f"ii.{setup}.R3", f"A1 absolute: pooled median Spearman {fmt(a1)} -> {'A1_USEFUL_ABSOLUTE' if a1[0] >= 0.5 else 'A1_NOT_USEFUL_ABSOLUTE'}", dict(a1=a1, cls="A1_USEFUL_ABSOLUTE" if a1[0] >= 0.5 else "A1_NOT_USEFUL_ABSOLUTE"))
                    d = boot(lambda idx: med(tab["A3"][idx] - tab["A1"][idx]), n, 1000)
                    say(f"ii.{setup}.R4", f"erase-corrected score A3 minus A1 (paired): {fmt(d)} -> {'CORRECTION_HELPS' if d[1] > 0 else ('CORRECTION_HURTS' if d[2] < 0 else 'CORRECTION_NO_DIFFERENCE')}", dict(d=d))
        # ceiling: read effect as predictor of margin effect
        ce = np.array([[spear(P[pi][l]["act_eff"][P[pi][l]["isr"]], np.abs(P[pi][l]["dm"])[P[pi][l]["isr"]]) for l in layers] for pi in range(n)])
        say(f"ii.{setup}.ceiling", f"ceiling for any read-level score: Spearman(actual read effect, |dm|) median {fmt(boot(lambda idx: med(ce[idx]), n, 500))}; by layer " + " ".join(f"{med(ce[:, j]):.2f}" for j in range(len(layers))))


# ------------------------------------------------------------------------------------------------------------------ part iv
def part_iv():
    for tag in [t for t in a.arch.split(",") if t]:
        f = D / f"arch_{tag}_{a.draw}.npz"
        if not f.exists():
            continue
        Z = np.load(f)
        par = Z["par"]
        tol = max(1e-3, 2 * med(par))
        big = Z["rel_edit"] >= 0.01
        for vi, vn in enumerate(("swap", "rand")):
            m1 = big[:, vi]
            ea, eab, ek = Z["e_alg"][:, vi][m1], Z["e_kabs"][:, vi][m1], Z["e_ker"][:, vi][m1]
            c1 = "EXACT_ALGEBRA" if (med(ea) <= 1e-4 and pct(ea, 99) <= 1e-3) else "NOT_EXACT_ALGEBRA"
            c2 = "EXACT_WITHIN_KERNEL_NOISE" if (med(eab) <= tol and pct(eab, 95) <= 3 * tol) else "NOT_WITHIN_TOLERANCE"
            say(f"iv.{tag}.{vn}", f"{tag} {vn}: passages {len(par)}, cells {int(m1.sum())}; parity floor median {med(par):.2e} (tol {tol:.1e}); e_alg med {med(ea):.2e} p99 {pct(ea, 99):.2e} -> {c1}; e_kabs med {med(eab):.2e} p95 {pct(eab, 95):.2e} -> {c2}; e_ker med {med(ek):.2e}",
                dict(c1=c1, c2=c2, e_alg_med=med(ea), e_kabs_med=med(eab), par_med=med(par), tol=tol, cells=int(m1.sum())))


if "i" in a.parts.split(","):
    part_i()
if "ii" in a.parts.split(","):
    part_ii()
if "iv" in a.parts.split(",") and a.arch:
    part_iv()
(D / f"an_{a.draw}.json").write_text(json.dumps(OUT, default=lambda o: o if not hasattr(o, "tolist") else o.tolist()))
