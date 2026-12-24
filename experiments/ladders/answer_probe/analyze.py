"""Analysis of the linear probe that asks whether the written answer can still be decoded from the linear layers' output (`tab:decodability`).

pub43 ZP4 analysis (CPU; numpy only).  Probes of the linear layers' read output o_t and of the residual stream at the question position, along the m-a-p GDN and DeltaNet
softmax-count ladders; behavioural usable effect from the same runs.  Everything below is the registered analysis ([record ZP4, not released]).

Probe: features (n x d) -> per-feature z-score with the training fold's mean / sd -> dual ridge one-vs-rest on one-hot targets, lambda = lam_rel * d, argmax.  No PCA (d = 2048 for the
primary O_SUM in every model, so dimension is matched by construction).  Labels: ANS = written answer (8 classes; 4-fold CV, folds = groups of subjects, so test subjects are unseen),
SUB = subject (16 / 12 classes; 4-fold CV, folds = groups of answers, so test answers are unseen).  acc is over all held-out items; z = (acc - 1/K) / (1 - 1/K).
Features: raw = the fact-line run; delta = fact-line run minus the neutral-line run (same arm, same filler and question).  O_SUM = sum over the model's linear layers of the
token-mixer output at the last token; O_ALL = their concatenation; A_SUM = sum over softmax layers (hybrids); O_l, R_l = one layer's mixer output / residual after block l.
Bootstrap (as coded): 2,000 resamples of SUBJECTS (the distinct query texts) with replacement, the same resampled subjects for every model of a ladder (so ratios to the pure model are
paired); the cross-validated predictions are FIXED (the CV is not refitted in a resample); percentile 95 % CIs; draws are resampled separately and pooled with equal weight.
Stages: pilot (draw P; writes pilot_decision.json incl. the chosen lam_rel), scored (draws A, B; writes an_scored.json / .txt).  Seeds >= 43400 (folds 43401, bootstrap 43499)."""
import argparse, json, sys
from pathlib import Path
import numpy as np
from experiments.ladders.answer_probe import design as D

LADDERS = {"gdn": [("g13", 0), ("h241", 1), ("h121", 2), ("h61", 4), ("h31", 8)], "dn": [("d13", 0), ("d241", 1), ("d121", 2), ("d61", 4), ("d31", 8)]}
FOLD_SEED = 43401
BOOT_SEED = 43499
NB = 2000
NPERM = 20
LAM_GRID = [0.01, 0.1, 1.0, 10.0]
ARM = {"vis": (0, 2), "hid": (1, 3)}                    # (fact run, neutral run) indices


# ------------------------------------------------------------------------------------------------ probe
def ridge_cv(X, y, K, fold, lam_rel):
    n, d = X.shape
    pred = np.empty(n, int)
    X = X.astype(np.float64)
    for f in range(4):
        te = fold == f
        tr = ~te
        mu = X[tr].mean(0)
        sd = X[tr].std(0)
        sd = sd + 1e-6 * sd.mean() + 1e-12
        A = (X[tr] - mu) / sd
        B = (X[te] - mu) / sd
        Y = np.eye(K)[y[tr]] - 1.0 / K
        G = A @ A.T
        alpha = np.linalg.solve(G + lam_rel * d * np.eye(G.shape[0]), Y)
        pred[te] = ((B @ A.T) @ alpha).argmax(1)
    return pred


def z_of(acc, K):
    return (acc - 1.0 / K) / (1.0 - 1.0 / K)


def subj_acc(correct, si, ns):
    """per-subject accuracy (equal items per subject in this design)."""
    return np.array([correct[si == s].mean() for s in range(ns)])


# ------------------------------------------------------------------------------------------------ data
class Cell:
    """one model x draw: activations (memory-mapped npz arrays loaded eagerly), item labels."""
    def __init__(self, acts, tag, draw):
        z = np.load(Path(acts) / f"{tag}_{draw}.npz")
        self.meta = json.load(open(Path(acts) / f"{tag}_{draw}.json"))
        self.attn, self.resid = z["attn"], z["resid"]
        self.ci_lg, self.ti_lg, self.cand = z["ci_lg"], z["ti_lg"], z["cand"]
        items = D.item_list(None, draw)[: self.attn.shape[0]]
        self.si = np.array([i[0] for i in items]); self.ci = np.array([i[1] for i in items])
        self.draw, self.tag = draw, tag
        soft = set(self.meta["softmax_layers"])
        self.lins = [l for l in range(24) if l not in soft]
        self.soft = sorted(soft)
        self.ns, self.nc = D.NS[draw], D.NC[draw]

    def feat(self, kind, arm, form):
        f, nn = ARM[arm]
        n = self.attn.shape[0]
        if kind == "OSUM":
            if not hasattr(self, "_osum"):
                self._osum = self.attn[:, :, self.lins].sum(2)
            a = self._osum
        elif kind == "OALL":
            a = self.attn[:, :, self.lins].reshape(n, 4, -1)
        elif kind == "ASUM":
            a = self.attn[:, :, self.soft].sum(2)
        elif kind.startswith("O_"):
            a = self.attn[:, :, int(kind[2:])]
        elif kind.startswith("R_"):
            a = self.resid[:, :, int(kind[2:])]
        else:
            raise ValueError(kind)
        return a[:, f] if form == "raw" else a[:, f] - a[:, nn]

    def labels(self, lab):
        return (self.ci, self.nc) if lab == "ans" else (self.si, self.ns)

    def margin(self, arm_idx):
        return self.ci_lg[:, arm_idx] - self.ti_lg[:, arm_idx]


def run_probe(cell, kind, arm, form, lab, lam_rel, fold_seed=FOLD_SEED, perm=None):
    y, K = cell.labels(lab)
    X = cell.feat(kind, arm, form)
    fo = D.folds(cell.draw, lab, fold_seed)[: len(y)]
    yy = y if perm is None else y[perm]
    pred = ridge_cv(X, yy, K, fo, lam_rel)
    correct = (pred == yy).astype(float)
    groups = cell.si
    return float(correct.mean()), subj_acc(correct, groups, cell.ns), K


# ------------------------------------------------------------------------------------------------ bootstrap helpers
def boot_idx(ns, draw, seed=BOOT_SEED, B=NB):
    return np.random.default_rng(seed + 10 * D.DRAW_IDX[draw]).integers(0, ns, size=(B, ns))


def ci(a):
    return [float(np.percentile(a, 2.5)), float(np.percentile(a, 97.5))]


def ratio_boot(num_sa, den_sa, K, idx):
    zn = z_of(num_sa[idx].mean(1), K)
    zd = z_of(den_sa[idx].mean(1), K)
    return zn / np.where(np.abs(zd) < 1e-9, np.nan, zd)


def label_rho(rho, lo, hi):
    if rho >= 0.8 and lo >= 0.6:
        return "ANSWER_IN_READ"
    if rho <= 0.4 and hi <= 0.6:
        return "ANSWER_LOST"
    return "PARTIAL"


# ------------------------------------------------------------------------------------------------ per-ladder analysis
def analyse_ladder(acts, lad, draws, lam_rel, full=True, log=print):
    res = {}
    for draw in draws:
        cells = {tag: Cell(acts, tag, draw) for tag, r in LADDERS[lad]}
        ns = cells[LADDERS[lad][0][0]].ns
        idx = boot_idx(ns, draw)
        out = dict(models={})
        tags = [t for t, r in LADDERS[lad]]
        for tag in tags:
            c = cells[tag]
            M = {}
            for arm in ("hid", "vis"):
                for form in ("raw", "delta"):
                    for lab in ("ans", "sub"):
                        acc, sa, K = run_probe(c, "OSUM", arm, form, lab, lam_rel)
                        M[f"OSUM_{arm}_{form}_{lab}"] = dict(acc=acc, z=z_of(acc, K), subj_acc=sa.tolist())
            # neutral-run control: the neutral-line features with the written-answer labels (c is not in the prompt) and with subject labels (the question names the subject)
            for arm in ("hid",):
                y, K = c.labels("ans")
                f, nn = ARM[arm]
                X = c.attn[:, nn][:, c.lins].sum(1)
                fo = D.folds(draw, "ans", FOLD_SEED)[: len(y)]
                pr = ridge_cv(X, y, K, fo, lam_rel)
                M["neutral_ans_acc"] = float((pr == y).mean())
                y2, K2 = c.labels("sub")
                fo2 = D.folds(draw, "sub", FOLD_SEED)[: len(y2)]
                pr2 = ridge_cv(X, y2, K2, fo2, lam_rel)
                M["neutral_sub_acc"] = float((pr2 == y2).mean())
            # label-permutation nulls (primary features)
            nulls = {}
            rng = np.random.default_rng(BOOT_SEED + 777 + D.DRAW_IDX[draw])
            for form in ("raw", "delta"):
                for lab in ("ans", "sub"):
                    y, K = c.labels(lab)
                    accs = []
                    for p in range(NPERM):
                        perm = rng.permutation(len(y))
                        accs.append(run_probe(c, "OSUM", "hid", form, lab, lam_rel, perm=perm)[0])
                    nulls[f"{form}_{lab}"] = dict(mean=float(np.mean(accs)), p975=float(np.percentile(accs, 97.5)), chance=1.0 / K)
            M["null"] = nulls
            # behaviour: usable effect U = mean over items of m(fact) - m(neutral), m = logit(written) - logit(true); choice accuracy among the written-answer candidates
            for arm, (f, nn) in ARM.items():
                u = (c.margin(f) - c.margin(nn))
                M[f"U_{arm}_subj"] = np.array([u[c.si == s].mean() for s in range(ns)]).tolist()
                M[f"U_{arm}"] = float(u.mean())
                M[f"choice_{arm}_F"] = float((c.cand[:, f].argmax(1) == c.ci).mean())
                M[f"choice_{arm}_N"] = float((c.cand[:, nn].argmax(1) == c.ci).mean())
            # read magnitude (hid): ||delta O_SUM|| / ||O_SUM neutral||
            f, nn = ARM["hid"]
            osum = c.feat("OSUM", "hid", "raw") if False else (c.attn[:, :, c.lins].sum(2))
            dn = np.linalg.norm(osum[:, f] - osum[:, nn], axis=1)
            nb = np.linalg.norm(osum[:, nn], axis=1)
            M["nu_subj"] = np.array([dn[c.si == s].mean() / nb[c.si == s].mean() for s in range(ns)]).tolist()
            M["nu"] = float(dn.mean() / nb.mean())
            if full:
                prof = {"R_ans_hid_raw": [], "R_sub_hid_delta": [], "R_ans_vis_raw": [], "O_ans_hid_raw": {}, "O_sub_hid_delta": {}}
                for l in range(24):
                    prof["R_ans_hid_raw"].append(z_of(run_probe(c, f"R_{l}", "hid", "raw", "ans", lam_rel)[0], c.nc))
                    prof["R_sub_hid_delta"].append(z_of(run_probe(c, f"R_{l}", "hid", "delta", "sub", lam_rel)[0], c.ns))
                    prof["R_ans_vis_raw"].append(z_of(run_probe(c, f"R_{l}", "vis", "raw", "ans", lam_rel)[0], c.nc))
                for l in c.lins:
                    prof["O_ans_hid_raw"][str(l)] = z_of(run_probe(c, f"O_{l}", "hid", "raw", "ans", lam_rel)[0], c.nc)
                    prof["O_sub_hid_delta"][str(l)] = z_of(run_probe(c, f"O_{l}", "hid", "delta", "sub", lam_rel)[0], c.ns)
                for kind in ("OALL", "ASUM"):
                    if kind == "ASUM" and not c.soft:
                        continue
                    prof[f"{kind}_ans_hid_raw"] = z_of(run_probe(c, kind, "hid", "raw", "ans", lam_rel)[0], c.nc)
                    prof[f"{kind}_ans_hid_delta"] = z_of(run_probe(c, kind, "hid", "delta", "ans", lam_rel)[0], c.nc)
                    prof[f"{kind}_ans_vis_raw"] = z_of(run_probe(c, kind, "vis", "raw", "ans", lam_rel)[0], c.nc)
                M["profile"] = prof
            M["checks"] = c.meta["checks"][draw]
            M["n_linear"] = len(c.lins)
            out["models"][tag] = M
            log(f"{lad} {draw} {tag}: z_ans(OSUM hid raw) {M['OSUM_hid_raw_ans']['z']:.3f}  z_sub(delta) {M['OSUM_hid_delta_sub']['z']:.3f}  U_hid {M['U_hid']:.2f}  nu {M['nu']:.3f}")
        # ratios to the pure model, paired subject bootstrap
        pure = tags[0]
        out["rungs"] = {}
        for tag, r in LADDERS[lad][1:]:
            Mp, Mr = out["models"][pure], out["models"][tag]
            R = {}
            for form in ("raw", "delta"):
                for arm in ("hid", "vis"):
                    k = f"OSUM_{arm}_{form}_ans"
                    rb = ratio_boot(np.array(Mr[k]["subj_acc"]), np.array(Mp[k]["subj_acc"]), cells[tag].nc, idx)
                    R[f"rho_ans_{arm}_{form}"] = dict(point=Mr[k]["z"] / Mp[k]["z"], ci=ci(rb), p_ge_0_8=float(np.nanmean(rb >= 0.8)), p_le_0_4=float(np.nanmean(rb <= 0.4)))
            k = "OSUM_hid_delta_sub"
            rb = ratio_boot(np.array(Mr[k]["subj_acc"]), np.array(Mp[k]["subj_acc"]), cells[tag].ns, idx)
            R["rho_sub_hid_delta"] = dict(point=Mr[k]["z"] / Mp[k]["z"], ci=ci(rb), p_ge_0_85=float(np.nanmean(rb >= 0.85)))
            k = "OSUM_hid_raw_sub"
            rb = ratio_boot(np.array(Mr[k]["subj_acc"]), np.array(Mp[k]["subj_acc"]), cells[tag].ns, idx)
            R["rho_sub_hid_raw"] = dict(point=Mr[k]["z"] / Mp[k]["z"], ci=ci(rb))
            for arm in ("hid", "vis"):
                up, ur = np.array(Mp[f"U_{arm}_subj"]), np.array(Mr[f"U_{arm}_subj"])
                rb = ur[idx].mean(1) / up[idx].mean(1)
                R[f"R_U_{arm}"] = dict(point=Mr[f"U_{arm}"] / Mp[f"U_{arm}"], ci=ci(rb), p_le_0_3=float(np.mean(rb <= 0.3)))
            npu, nru = np.array(Mp["nu_subj"]), np.array(Mr["nu_subj"])
            rb = nru[idx].mean(1) / npu[idx].mean(1)
            R["nu_ratio"] = dict(point=Mr["nu"] / Mp["nu"], ci=ci(rb))
            # decoupling gap: rho_ans (raw, hid) minus R_U (hid), paired
            rb1 = ratio_boot(np.array(Mr["OSUM_hid_raw_ans"]["subj_acc"]), np.array(Mp["OSUM_hid_raw_ans"]["subj_acc"]), cells[tag].nc, idx)
            up, ur = np.array(Mp["U_hid_subj"]), np.array(Mr["U_hid_subj"])
            rb2 = ur[idx].mean(1) / up[idx].mean(1)
            R["gap_rho_minus_RU"] = dict(point=R["rho_ans_hid_raw"]["point"] - R["R_U_hid"]["point"], ci=ci(rb1 - rb2))
            # final-residual retention
            if full:
                zp = Mp["profile"]["R_ans_hid_raw"][23]; zr = Mr["profile"]["R_ans_hid_raw"][23]
                R["rho_res_last"] = zr / zp if zp > 1e-9 else None
            R["label"] = label_rho(R["rho_ans_hid_raw"]["point"], R["rho_ans_hid_raw"]["ci"][0], R["rho_ans_hid_raw"]["ci"][1])
            R["label_delta"] = label_rho(R["rho_ans_hid_delta"]["point"], R["rho_ans_hid_delta"]["ci"][0], R["rho_ans_hid_delta"]["ci"][1])
            R["rung"] = r
            out["rungs"][tag] = R
        # robustness of the deciding label (rung 8): 30 fold partitions and 30 bootstrap seeds
        tag8 = LADDERS[lad][-1][0]
        rob = {"fold": [], "boot": []}
        for s in range(30):
            zp = z_of(run_probe(cells[pure], "OSUM", "hid", "raw", "ans", lam_rel, fold_seed=43500 + s)[0], cells[pure].nc)
            zr_, sar, _ = run_probe(cells[tag8], "OSUM", "hid", "raw", "ans", lam_rel, fold_seed=43500 + s)
            rob["fold"].append(z_of(zr_, cells[tag8].nc) / zp)
        sap = np.array(out["models"][pure]["OSUM_hid_raw_ans"]["subj_acc"]); sar = np.array(out["models"][tag8]["OSUM_hid_raw_ans"]["subj_acc"])
        reg = out["rungs"][tag8]["label"]
        flips_b = 0
        for s in range(30):
            ib = boot_idx(ns, draw, seed=BOOT_SEED + 1000 + 37 * s)
            rb = ratio_boot(sar, sap, cells[tag8].nc, ib)
            pt = out["rungs"][tag8]["rho_ans_hid_raw"]["point"]
            flips_b += label_rho(pt, *ci(rb)) != reg
        pts = np.array(rob["fold"])
        pl = lambda p: "ANSWER_IN_READ" if p >= 0.8 else ("ANSWER_LOST" if p <= 0.4 else "PARTIAL")  # noqa: E731  (point-estimate class only)
        reg_pt = out["rungs"][tag8]["rho_ans_hid_raw"]["point"]
        out["robust"] = dict(fold_rho=[float(x) for x in pts], fold_rho_range=[float(pts.min()), float(pts.max())],
                             fold_point_class_agree=float(np.mean([pl(p) == pl(reg_pt) for p in pts])), boot_label_flip_rate=flips_b / 30.0, registered_label=reg)
        # gates
        g = {}
        zpure = out["models"][pure]["OSUM_hid_raw_ans"]["z"]
        g["G1_pure_z"] = dict(value=zpure, pass_=bool(zpure >= 0.70))
        nulls_ok = all(out["models"][t]["null"][k]["p975"] <= out["models"][t]["null"][k]["chance"] + 0.10 for t in tags for k in out["models"][t]["null"])
        neut_ok = all(out["models"][t]["neutral_ans_acc"] <= 1.0 / cells[t].nc + 0.10 for t in tags)
        g["G1_null_ok"] = bool(nulls_ok); g["G1_neutral_ans_ok"] = bool(neut_ok)
        Up = out["models"][pure]["U_hid"]
        g["G2_U_pure"] = dict(value=Up, pass_=bool(Up >= 3.0))
        g["G2_RU8"] = dict(value=out["rungs"][tag8]["R_U_hid"]["point"], pass_=bool(out["rungs"][tag8]["R_U_hid"]["point"] <= 0.30))
        g["G1"] = bool(g["G1_pure_z"]["pass_"] and nulls_ok and neut_ok)
        g["G2"] = bool(g["G2_U_pure"]["pass_"] and g["G2_RU8"]["pass_"])
        out["gates"] = g
        lab8 = out["rungs"][tag8]["label"]
        out["label8"] = lab8 if (g["G1"] and g["G2"]) else "NOT-TESTABLE"
        out["label8_ungated"] = lab8
        res[draw] = out
    return res


def ladder_verdict(res):
    labs = {d: res[d]["label8"] for d in res}
    ung = {d: res[d]["label8_ungated"] for d in res}
    v = labs[list(labs)[0]] if len(set(labs.values())) == 1 else "DRAW-DEPENDENT"
    return dict(by_draw=labs, ungated_by_draw=ung, verdict=v)


# ------------------------------------------------------------------------------------------------ report
def fmt(res, lad):
    L = []
    for draw, out in res.items():
        L.append(f"=== {lad} draw {draw}: gates {json.dumps({k: (v if not isinstance(v, dict) else v) for k, v in out['gates'].items()})}")
        L.append(f"    label at rung 8: {out['label8']} (ungated {out['label8_ungated']}); robustness {json.dumps(out['robust'], default=float)[:300]}")
        for tag, r in LADDERS[lad]:
            M = out["models"][tag]
            s = f"  {tag}: z_ans hid raw {M['OSUM_hid_raw_ans']['z']:.3f} delta {M['OSUM_hid_delta_ans']['z']:.3f} | vis raw {M['OSUM_vis_raw_ans']['z']:.3f} | z_sub raw {M['OSUM_hid_raw_sub']['z']:.3f} delta {M['OSUM_hid_delta_sub']['z']:.3f} | U_hid {M['U_hid']:.2f} U_vis {M['U_vis']:.2f} | choice hid F {M['choice_hid_F']:.2f} N {M['choice_hid_N']:.2f} | nu {M['nu']:.3f} | neutral ans acc {M['neutral_ans_acc']:.3f} sub acc {M['neutral_sub_acc']:.3f}"
            L.append(s)
            if "profile" in M:
                L.append("     R_ans(hid raw) by block: " + " ".join(f"{x:.2f}" for x in M["profile"]["R_ans_hid_raw"]))
        for tag, R in out["rungs"].items():
            L.append(f"  rung {R['rung']} ({tag}): rho_ans raw {R['rho_ans_hid_raw']['point']:.3f} {R['rho_ans_hid_raw']['ci']} -> {R['label']}; delta {R['rho_ans_hid_delta']['point']:.3f} -> {R['label_delta']}; vis {R['rho_ans_vis_raw']['point']:.3f}; rho_sub(delta) {R['rho_sub_hid_delta']['point']:.3f} {R['rho_sub_hid_delta']['ci']}; R_U(hid) {R['R_U_hid']['point']:.3f} {R['R_U_hid']['ci']}; gap {R['gap_rho_minus_RU']['point']:.3f} {R['gap_rho_minus_RU']['ci']}; nu ratio {R['nu_ratio']['point']:.3f}; rho_res_last {R.get('rho_res_last')}")
    return "\n".join(L)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True, choices=["pilot", "scored", "selftest"])
    ap.add_argument("--acts", default="results/answer_probe/acts"); ap.add_argument("--out", default="results/answer_probe")
    ap.add_argument("--lam", default=None, help="lam_rel for the scored stage (default: read pilot_decision.json)")
    ap.add_argument("--pilot-tags", default="g13,h31,d13,d31")
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    if a.stage == "selftest":
        return selftest()
    if a.stage == "pilot":
        pt = a.pilot_tags.split(",")
        rep = {}
        zs = {}
        for lam in LAM_GRID:
            zs[lam] = []
            for tag in pt:
                if tag not in ("g13", "d13"):
                    continue
                c = Cell(a.acts, tag, "P")
                zs[lam].append(np.mean([z_of(run_probe(c, "OSUM", "hid", form, "ans", lam)[0], c.nc) for form in ("raw", "delta")]))
        score = {lam: float(np.mean(v)) for lam, v in zs.items()}
        best = max(LAM_GRID, key=lambda l: (round(score[l], 6), l))                     # ties -> the largest lam_rel
        rep["lam_scores_pure_models"] = {str(k): v for k, v in score.items()}
        rep["lam_rel"] = best
        # pilot gates with the chosen lam: pure z, nulls, neutral control, behaviour at rung 8, per ladder present in the pilot
        for lad, (pure, r8) in {"gdn": ("g13", "h31"), "dn": ("d13", "d31")}.items():
            if pure not in pt or r8 not in pt:
                continue
            cp, c8 = Cell(a.acts, pure, "P"), Cell(a.acts, r8, "P")
            row = {}
            for nm, c in (("pure", cp), ("r8", c8)):
                row[nm] = dict(z_ans_hid_raw=z_of(run_probe(c, "OSUM", "hid", "raw", "ans", best)[0], c.nc),
                               z_ans_hid_delta=z_of(run_probe(c, "OSUM", "hid", "delta", "ans", best)[0], c.nc),
                               z_sub_hid_delta=z_of(run_probe(c, "OSUM", "hid", "delta", "sub", best)[0], c.ns),
                               z_sub_hid_raw=z_of(run_probe(c, "OSUM", "hid", "raw", "sub", best)[0], c.ns),
                               U_hid=float((c.margin(1) - c.margin(3)).mean()), U_vis=float((c.margin(0) - c.margin(2)).mean()),
                               choice_hid_F=float((c.cand[:, 1].argmax(1) == c.ci).mean()), choice_hid_N=float((c.cand[:, 3].argmax(1) == c.ci).mean()),
                               checks=c.meta["checks"]["P"])
                rng = np.random.default_rng(BOOT_SEED + 5)
                y, K = c.labels("ans")
                nacc = [run_probe(c, "OSUM", "hid", "raw", "ans", best, perm=rng.permutation(len(y)))[0] for _ in range(NPERM)]
                row[nm]["null_ans_p975"] = float(np.percentile(nacc, 97.5))
                f, nn = ARM["hid"]
                X = c.attn[:, nn][:, c.lins].sum(1)
                fo = D.folds("P", "ans", FOLD_SEED)[: len(y)]
                row[nm]["neutral_ans_acc"] = float((ridge_cv(X, y, K, fo, best) == y).mean())
            row["R_U8"] = row["r8"]["U_hid"] / row["pure"]["U_hid"]
            row["rho_ans8_raw"] = row["r8"]["z_ans_hid_raw"] / row["pure"]["z_ans_hid_raw"]
            row["go"] = dict(pure_z=bool(row["pure"]["z_ans_hid_raw"] >= 0.70 and row["pure"]["z_ans_hid_delta"] >= 0.70), RU8=bool(row["R_U8"] <= 0.30),
                             null=bool(max(row["pure"]["null_ans_p975"], row["r8"]["null_ans_p975"]) <= 0.125 + 0.10),
                             neutral=bool(max(row["pure"]["neutral_ans_acc"], row["r8"]["neutral_ans_acc"]) <= 0.125 + 0.10), U_pure=bool(row["pure"]["U_hid"] >= 3.0))
            row["go_all"] = all(row["go"].values())
            rep[lad] = row
        json.dump(rep, open(out / "pilot_decision.json", "w"), indent=1)
        print(json.dumps(rep, indent=1, default=float))
        return
    lam = float(a.lam) if a.lam else json.load(open(out / "pilot_decision.json"))["lam_rel"]
    allres = {}
    txt = []
    for lad in ("gdn", "dn"):
        res = analyse_ladder(a.acts, lad, ["A", "B"], lam)
        allres[lad] = dict(draws=res, verdict=ladder_verdict(res))
        txt.append(fmt(res, lad)); txt.append(f"VERDICT {lad}: {allres[lad]['verdict']}")
    vs = {l: allres[l]["verdict"]["verdict"] for l in allres}
    allres["lam_rel"] = lam
    allres["cross_ladder"] = vs
    txt.append(f"CROSS-LADDER {vs}  lam_rel {lam}")
    json.dump(allres, open(out / "an_scored.json", "w"), indent=1, default=float)
    open(out / "an_scored.txt", "w").write("\n".join(txt) + "\n")
    print("\n".join(txt))


def selftest():
    """synthetic checks: a planted answer signal is recovered by held-out-group CV at high accuracy and by no probe when the labels are permuted; z / ratio helpers."""
    rng = np.random.default_rng(1)
    n, d = 256, 300
    items = D.item_list(None, "A")
    si = np.array([i[0] for i in items]); ci = np.array([i[1] for i in items])
    W = rng.normal(size=(8, d))
    X = rng.normal(size=(n, d)) * 3 + 1.5 * W[ci]
    fo = D.folds("A", "ans", 5)
    acc = (ridge_cv(X, ci, 8, fo, 1.0) == ci).mean()
    Xn = rng.normal(size=(n, d))
    accn = (ridge_cv(Xn, ci, 8, fo, 1.0) == ci).mean()
    assert acc > 0.9 and abs(accn - 0.125) < 0.08, (acc, accn)
    assert abs(z_of(0.125, 8)) < 1e-12 and abs(z_of(1.0, 8) - 1) < 1e-12
    sa = subj_acc((ci == ci).astype(float), si, 16)
    assert sa.shape == (16,) and (sa == 1).all()
    idx = boot_idx(16, "A")
    rb = ratio_boot(np.full(16, 0.5), np.full(16, 1.0), 8, idx)
    assert np.allclose(rb, z_of(0.5, 8))
    assert label_rho(0.9, 0.7, 1.0) == "ANSWER_IN_READ" and label_rho(0.3, 0.1, 0.5) == "ANSWER_LOST" and label_rho(0.6, 0.4, 0.8) == "PARTIAL"
    print(dict(acc_planted=float(acc), acc_null=float(accn), ok=True))


if __name__ == "__main__":
    main()
