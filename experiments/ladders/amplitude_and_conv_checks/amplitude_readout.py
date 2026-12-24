"""pub46 RV1 check A (CPU job; numpy + safetensors + tokenizer): amplitude-sensitive readouts of the answer component in the summed linear-attention output O_SUM at the
question token, along the m-a-p GDN (draws A, B, C) and DeltaNet (draws A, B) softmax ladders, from ZP4's saved activations.  Registration: [record pub46_RV1, not released], A.2-A.3.

Per model and draw (hid arm):  U, R_U (recomputed);  A = unbiased answer-component amplitude (cross-subject inner products of within-subject-centred class means);
sep / spread / SNR along leave-one-subject-out class-mean directions;  DLA = <gamma * (W_U[written] - W_U[true]) / rms(resid_last F_hid), Delta O_SUM>.
Bootstrap: 2,000 subject resamples, seed 43499 + 10 * draw index (ZP4's), paired across the ladder.  Outputs <out>/an_ampl.json and an_ampl.txt."""
from hybridmem import paths
import argparse, json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from experiments.ladders.answer_probe import design as D

D.NS["C"], D.NC["C"], D.NF["C"], D.DRAW_IDX["C"] = 16, 8, 2, 3
LADDERS = {"gdn": [("g13", 0), ("h241", 1), ("h121", 2), ("h61", 4), ("h31", 8)], "dn": [("d13", 0), ("d241", 1), ("d121", 2), ("d61", 4), ("d31", 8)]}
DRAWS = {"gdn": ["A", "B", "C"], "dn": ["A", "B"]}
HF = {"g13": "GatedDeltaNet-pure", "h241": "GatedDeltaNet-hybrid-24-1", "h121": "GatedDeltaNet-hybrid-12-1", "h61": "GatedDeltaNet-hybrid-6-1", "h31": "GatedDeltaNet-hybrid-3-1",
      "d13": "DeltaNet-pure", "d241": "DeltaNet-hybrid-24-1", "d121": "DeltaNet-hybrid-12-1", "d61": "DeltaNet-hybrid-6-1", "d31": "DeltaNet-hybrid-3-1"}
HUB = str(paths.HF_HUB)
BOOT_SEED, NB, EPS = 43499, 2000, 1e-6
F_HID, N_HID = 1, 3
THR_Q = 2.0
L = []


def p(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); L.append(s)


def ci(x):
    x = np.asarray(x, float); x = x[np.isfinite(x)]
    return [float(np.percentile(x, 2.5)), float(np.percentile(x, 97.5))]


def snap(tag):
    return next(Path(HUB, f"models--m-a-p--1.3B-100B-{HF[tag]}", "snapshots").iterdir())


def head_weights(tag, tok_ids):
    """final RMSNorm weight and the unembedding rows of tok_ids (lm_head, or the tied embedding)."""
    from safetensors import safe_open
    d = snap(tag)
    wm = json.load(open(d / "model.safetensors.index.json"))["weight_map"]
    cfg = json.load(open(d / "config.json"))
    norm_k = [k for k in wm if k.endswith("norm.weight") and ".layers." not in k]
    assert len(norm_k) == 1, norm_k
    assert not any(k.endswith("norm.bias") and ".layers." not in k for k in wm), "final norm has a bias"
    if "lm_head.weight" in wm and not cfg.get("tie_word_embeddings"):
        uk = "lm_head.weight"
    else:
        uk = [k for k in wm if k.endswith("embeddings.weight") or k.endswith("embed_tokens.weight")][0]
    assert not any(k.startswith("lm_head.bias") for k in wm)
    with safe_open(str(d / wm[norm_k[0]]), "np") as f:
        g = f.get_tensor(norm_k[0]).astype(np.float64)
    with safe_open(str(d / wm[uk]), "np") as f:
        sl = f.get_slice(uk)
        U = np.stack([sl[int(t):int(t) + 1][0] for t in tok_ids]).astype(np.float64)
    return g, U, dict(norm=norm_k[0], unembed=uk, tied=bool(cfg.get("tie_word_embeddings")), eps=cfg.get("norm_eps"))


def token_ids(design, draw):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(str(snap("g13")))
    tok2 = AutoTokenizer.from_pretrained(str(snap("d13")))
    fid = lambda t, w: t(" " + w, add_special_tokens=False).input_ids[0]  # noqa: E731
    Dd = design[draw]
    cand = [fid(tok, a) for a in Dd["answers"]]
    true = [fid(tok, s[1]) for s in Dd["subjects"]]
    assert cand == [fid(tok2, a) for a in Dd["answers"]] and true == [fid(tok2, s[1]) for s in Dd["subjects"]]
    return cand, true


class Cell:
    def __init__(self, acts, tag, draw, cand, true):
        z = np.load(Path(acts) / f"{tag}_{draw}.npz")
        meta = json.load(open(Path(acts) / f"{tag}_{draw}.json"))
        soft = set(meta["softmax_layers"])
        self.lins = [l for l in range(24) if l not in soft]
        attn = z["attn"]
        self.osum = attn[:, :, self.lins].sum(2).astype(np.float64)                # [n, 4, d]
        self.mix = attn[:, [F_HID, N_HID]].astype(np.float64)                      # [n, 2, 24, d]
        resid = z["resid"]
        self.rlast = resid[:, [F_HID, N_HID], 23].astype(np.float64)               # [n, 2, d]
        self.rin = None
        self.mlp_res = resid[:, [F_HID, N_HID]].astype(np.float64)                 # residual after every block [n, 2, 24, d]
        self.ci_lg, self.ti_lg = z["ci_lg"].astype(np.float64), z["ti_lg"].astype(np.float64)
        items = D.item_list(None, draw)
        n = attn.shape[0]
        assert n == len(items), (n, len(items))
        self.si = np.array([i[0] for i in items]); self.ci = np.array([i[1] for i in items])
        self.ns, self.nc = D.NS[draw], D.NC[draw]
        self.cand_tok = np.array([cand[c] for c in self.ci]); self.true_tok = np.array([true[s] for s in self.si])
        self.tag, self.draw = tag, draw

    def margin(self, a):
        return self.ci_lg[:, a] - self.ti_lg[:, a]


def amplitude_parts(cell):
    """per-subject pieces: d[s, c] (within-subject-centred class means of Delta), G[s, s'] = (1/C) sum_c <d_sc, d_s'c>;  LOSO projections -> per-subject sep / ss."""
    Dl = cell.osum[:, F_HID] - cell.osum[:, N_HID]                            # [n, d]
    ns, nc = cell.ns, cell.nc
    x = np.zeros((ns, nc, Dl.shape[1]))
    for s in range(ns):
        for c in range(nc):
            x[s, c] = Dl[(cell.si == s) & (cell.ci == c)].mean(0)
    d = x - x.mean(1, keepdims=True)
    G = np.einsum("scd,tcd->st", d, d) / nc
    # LOSO directions and item projections
    tot = d.sum(0)                                                             # [c, d]
    sep_sc = np.zeros((ns, nc)); var_in = np.zeros((ns, nc)); var_out = np.zeros((ns, nc)); n_in = np.zeros((ns, nc)); n_out = np.zeros((ns, nc))
    snr_items = {}
    for s in range(ns):
        m = cell.si == s
        Xs = Dl[m] - Dl[m].mean(0)
        cs = cell.ci[m]
        for c in range(nc):
            u = (tot[c] - d[s, c]) / (ns - 1)
            u = u / max(np.linalg.norm(u), 1e-12)
            pr = Xs @ u
            a, b = pr[cs == c], pr[cs != c]
            sep_sc[s, c] = a.mean() - b.mean()
            var_in[s, c] = ((a - a.mean()) ** 2).sum(); n_in[s, c] = len(a)
            var_out[s, c] = ((b - b.mean()) ** 2).sum(); n_out[s, c] = len(b)
    return dict(G=G, sep=sep_sc, vin=var_in, vout=var_out, nin=n_in, nout=n_out, dnorm=np.linalg.norm(Dl, axis=1))


def amp_from_G(G, idx):
    """unbiased A^2 from the subject Gram matrix over resampled subjects idx (pairs of the same original subject excluded)."""
    sub = G[np.ix_(idx, idx)]
    valid = idx[:, None] != idx[None, :]
    return sub[valid].mean()


def sep_snr(P, idx):
    sep = P["sep"][idx].mean()                                                 # mean over subjects and classes
    num = P["vin"][idx].sum(0) + P["vout"][idx].sum(0)                         # per class pooled SS
    den = P["nin"][idx].sum(0) + P["nout"][idx].sum(0) - 2 * len(idx)
    spread_c = np.sqrt(num / np.maximum(den, 1))
    sep_c = P["sep"][idx].mean(0)
    return sep, float(spread_c.mean()), float((sep_c / spread_c).mean())


def dla_parts(cell, g, Uw, cand, true):
    """per item: g_i = gamma * (W_U[written] - W_U[true]) / rms_F;  DLA of Delta O_SUM;  identity checks."""
    tok_rows = {t: k for k, t in enumerate(list(cand) + list(true))}
    wc = Uw[[tok_rows[t] for t in cell.cand_tok]]
    wt = Uw[[tok_rows[t] for t in cell.true_tok]]
    w = (wc - wt) * g[None]
    rmsF = np.sqrt((cell.rlast[:, 0] ** 2).mean(1) + EPS)
    rmsN = np.sqrt((cell.rlast[:, 1] ** 2).mean(1) + EPS)
    gi = w / rmsF[:, None]
    mF = (gi * cell.rlast[:, 0]).sum(1)
    mN = (w * cell.rlast[:, 1]).sum(1) / rmsN
    idF = float(np.abs(mF - cell.margin(F_HID)).max()); idN = float(np.abs(mN - cell.margin(N_HID)).max())
    Dl = cell.osum[:, F_HID] - cell.osum[:, N_HID]
    dla = (gi * Dl).sum(1)
    # exact decomposition: m_F - m_N = <g_F, r_F - r_N> + <w, r_N> (1/rms_F - 1/rms_N);  r_F - r_N = sum of every block's change (embedding at the read position is identical)
    dres = cell.rlast[:, 0] - cell.rlast[:, 1]
    blocks = cell.mlp_res[:, 0] - cell.mlp_res[:, 1]                           # residual change after each block
    per_block = np.diff(np.concatenate([np.zeros_like(blocks[:, :1]), blocks], 1), axis=1)   # change added by block l (mixer + MLP)
    sum_blocks = (gi * per_block.sum(1)).sum(1)
    scale = (w * cell.rlast[:, 1]).sum(1) * (1 / rmsF - 1 / rmsN)
    U_i = cell.margin(F_HID) - cell.margin(N_HID)
    dec_err = float(np.abs(sum_blocks + scale - U_i).max())
    mix_d = cell.mix[:, 0] - cell.mix[:, 1]                                    # [n, 24, d] per-layer mixer change
    dla_layer = np.einsum("nd,nld->nl", gi, mix_d)
    lin_dla_sum_err = float(np.abs(dla_layer[:, cell.lins].sum(1) - dla).max())
    proj = (w * Dl).sum(1)                                                     # POST HOC: rms-free projection <gamma (w_c - w_t), Delta>
    return dict(dla=dla, proj=proj, rmsF=rmsF, idF=idF, idN=idN, dec_err=dec_err, dla_layer=dla_layer.mean(0), dla_total_direct=float((gi * dres).sum(1).mean()), scale_mean=float(scale.mean()),
                lin_sum_err=lin_dla_sum_err)


def label_q(lo, hi):
    if hi <= THR_Q:
        return "SIGNAL_ACCOUNTS"
    if lo >= THR_Q:
        return "INFLUENCE_DROP"
    return "INTERMEDIATE"


def subj_mean(v, si, ns):
    return np.array([v[si == s].mean() for s in range(ns)])


def analyse(acts, lad, draw, design, rho):
    cand, true = token_ids(design, draw)
    ns = D.NS[draw]
    idx = np.random.default_rng(BOOT_SEED + 10 * D.DRAW_IDX[draw]).integers(0, ns, size=(NB, ns))
    full = np.arange(ns)
    per = {}
    for tag, r in LADDERS[lad]:
        cell = Cell(acts, tag, draw, cand, true)
        g, Uw, hinfo = head_weights(tag, list(cand) + list(true))
        P = amplitude_parts(cell)
        Q = dla_parts(cell, g, Uw, cand, true)
        assert Q["idF"] < 1e-2 and Q["idN"] < 1e-2 and Q["dec_err"] < 1e-2 and Q["lin_sum_err"] < 1e-6, (tag, draw, Q["idF"], Q["idN"], Q["dec_err"])
        U_i = cell.margin(F_HID) - cell.margin(N_HID)
        Us = subj_mean(U_i, cell.si, ns); DLs = subj_mean(Q["dla"], cell.si, ns)
        # POST HOC (added after the registered summary was seen; descriptive only): scale-normalised amplitude and the DLA split
        baseO = subj_mean(np.linalg.norm(cell.osum[:, N_HID], axis=1), cell.si, ns)
        rmsS = subj_mean(Q["rmsF"], cell.si, ns); invrS = subj_mean(1.0 / Q["rmsF"], cell.si, ns); PRs = subj_mean(Q["proj"], cell.si, ns)
        A2 = amp_from_G(P["G"], full); sep, spread, snr = sep_snr(P, full)
        bA = np.array([amp_from_G(P["G"], ix) for ix in idx])
        bS = np.array([sep_snr(P, ix) for ix in idx])
        per[tag] = dict(r=r, U=float(U_i.mean()), U_b=Us[idx].mean(1), DLA=float(Q["dla"].mean()), DLA_b=DLs[idx].mean(1),
                        A=float(np.sqrt(max(A2, 0))), A_b=np.sqrt(np.maximum(bA, 0)), A2=float(A2),
                        sep=sep, spread=spread, snr=snr, sep_b=bS[:, 0], spread_b=bS[:, 1], snr_b=bS[:, 2],
                        baseO=float(baseO.mean()), baseO_b=baseO[idx].mean(1), rms=float(rmsS.mean()), rms_b=rmsS[idx].mean(1),
                        invr=float(invrS.mean()), invr_b=invrS[idx].mean(1), PROJ=float(PRs.mean()), PROJ_b=PRs[idx].mean(1),
                        Arel=float(np.sqrt(max(A2, 0)) / baseO.mean()), Arel_b=np.sqrt(np.maximum(bA, 0)) / baseO[idx].mean(1),
                        Arms=float(np.sqrt(max(A2, 0)) / rmsS.mean()), Arms_b=np.sqrt(np.maximum(bA, 0)) / rmsS[idx].mean(1),
                        dnorm=float(P["dnorm"].mean()), checks=dict(idF=Q["idF"], idN=Q["idN"], dec_err=Q["dec_err"], lin_sum_err=Q["lin_sum_err"]),
                        head=hinfo, dla_total_direct=Q["dla_total_direct"], scale_mean=Q["scale_mean"],
                        dla_layer={str(l): float(Q["dla_layer"][l]) for l in range(24)}, lins=cell.lins)
        p(f"  {lad} {draw} {tag}: U {per[tag]['U']:.3f}  A {per[tag]['A']:.3f}  sep {sep:.3f} spread {spread:.3f} SNR {snr:.3f}  DLA {per[tag]['DLA']:.3f}  "
          f"|Delta| {per[tag]['dnorm']:.2f}  checks {per[tag]['checks']}")
    pure = LADDERS[lad][0][0]
    out = {}
    for tag, r in LADDERS[lad]:
        x, y = per[tag], per[pure]
        row = dict(r=r, U=x["U"], A=x["A"], sep=x["sep"], spread=x["spread"], snr=x["snr"], DLA=x["DLA"], dnorm=x["dnorm"], checks=x["checks"], head=x["head"],
                   dla_total_direct=x["dla_total_direct"], scale_mean=x["scale_mean"], dla_layer=x["dla_layer"], dec=rho.get("rho", {}).get(tag),
                   U_zp4=rho.get("U", {}).get(tag))
        if row["U_zp4"] is not None:
            assert abs(row["U_zp4"] - row["U"]) < 1e-3, (tag, row["U_zp4"], row["U"])
        for k, kb in (("R_U", "U"), ("a", "A"), ("sep_ratio", "sep"), ("snr_ratio", "snr"), ("dla_ratio", "DLA"), ("spread_ratio", "spread"),
                      ("ph_a_rel_osumN", "Arel"), ("ph_a_rel_rms", "Arms"), ("ph_invrms_ratio", "invr"), ("ph_proj_ratio", "PROJ"), ("ph_baseO_ratio", "baseO"), ("ph_rms_ratio", "rms")):
            pt = x[kb] / y[kb]
            bb = x[kb + "_b"] / y[kb + "_b"]
            row[k] = float(pt); row[k + "_ci"] = ci(bb); row["_b_" + k] = bb
        row["dla_share_of_U"] = x["DLA"] / x["U"]; row["dla_share_of_U_ci"] = ci(x["DLA_b"] / x["U_b"])
        row["nu_ratio"] = x["dnorm"] / y["dnorm"]
        if r > 0:
            for k in ("a", "sep_ratio", "snr_ratio", "dla_ratio", "ph_a_rel_osumN", "ph_a_rel_rms"):
                qb = row["_b_" + k] / row["_b_R_U"]
                row["q_" + k] = float(row[k] / row["R_U"]); row["q_" + k + "_ci"] = ci(qb)
                row["phi_" + k] = float(np.log(row[k]) / np.log(row["R_U"])) if row[k] > 0 else float("nan")
                with np.errstate(invalid="ignore", divide="ignore"):
                    row["phi_" + k + "_ci"] = ci(np.log(row["_b_" + k]) / np.log(row["_b_R_U"]))
                row["label_" + k] = label_q(*row["q_" + k + "_ci"])
        for k in list(row):
            if k.startswith("_b_"):
                del row[k]
        out[tag] = row
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default=str(Path("results/answer_probe/acts")))
    ap.add_argument("--design", default=str(Path("results/answer_probe/design.json")))
    ap.add_argument("--design-c", default=str(Path("results/answer_probe_draw3/design_ext.json")))
    ap.add_argument("--an", default=str(Path("results/answer_probe/an_scored.json")))
    ap.add_argument("--an-c", default=str(Path("results/answer_probe_draw3/an_zp4c.json")))
    ap.add_argument("--out", default="results/amplitude_and_conv_checks")
    ap.add_argument("--ladders", default="gdn,dn")
    a = ap.parse_args()
    design = json.load(open(a.design))
    dc = json.load(open(a.design_c))
    design["C"] = dc["C"]
    for k in ("A", "B"):
        if k in dc:
            assert dc[k] == design[k], f"design {k} differs"
    an = json.load(open(a.an)); anc = json.load(open(a.an_c))
    res = {}
    for lad in a.ladders.split(","):
        for draw in DRAWS[lad]:
            rho = {}
            try:
                src = anc if draw == "C" else an
                rho = extract_rho(src, lad, draw)
            except Exception as e:  # decodability is copied from ZP4 for the table only; a lookup failure is reported, not fatal
                p(f"  rho lookup failed for {lad} {draw}: {e!r}")
            p(f"== {lad} draw {draw}")
            res[f"{lad}_{draw}"] = analyse(a.acts, lad, draw, design, rho)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(out / "an_ampl.json", "w"), indent=1)
    p("\nSummary (hid arm; ratios to the pure checkpoint; 95 % CI over subjects)")
    p("series draw n | dec | R_U [CI] | a [CI] | sep ratio [CI] | SNR ratio [CI] | DLA ratio [CI] | q_a [CI] label | phi_a | DLA/U")
    for key, rows in res.items():
        for tag, x in rows.items():
            if x["r"] == 0:
                continue
            f = lambda k: f"{x[k]:.3f} [{x[k+'_ci'][0]:.3f}, {x[k+'_ci'][1]:.3f}]"  # noqa: E731
            p(f"{key} {x['r']} | {x['dec']} | {f('R_U')} | {f('a')} | {f('sep_ratio')} | {f('snr_ratio')} | {f('dla_ratio')} | {f('q_a')} {x['label_a']} | {x['phi_a']:.2f} | {x['dla_share_of_U']:.2f}")
    p("\nPOST HOC (descriptive; added after the registered summary was seen): amplitude normalised by the checkpoint's own scale, and the DLA split")
    p("series draw n | R_U | a (raw, registered) | a / ||O_SUM(N)|| ratio [CI] q | a / rms(final resid) ratio [CI] q | ||O_SUM(N)|| ratio | rms ratio | DLA ratio = proj ratio x 1/rms ratio | DLA ratio / a")
    for key, rows in res.items():
        for tag, x in rows.items():
            if x["r"] == 0:
                continue
            f = lambda k: f"{x[k]:.3f} [{x[k+'_ci'][0]:.3f}, {x[k+'_ci'][1]:.3f}]"  # noqa: E731
            p(f"{key} {x['r']} | {x['R_U']:.3f} | {x['a']:.3f} | {f('ph_a_rel_osumN')} q {x['q_ph_a_rel_osumN']:.2f} [{x['q_ph_a_rel_osumN_ci'][0]:.2f}, {x['q_ph_a_rel_osumN_ci'][1]:.2f}] | "
              f"{f('ph_a_rel_rms')} q {x['q_ph_a_rel_rms']:.2f} [{x['q_ph_a_rel_rms_ci'][0]:.2f}, {x['q_ph_a_rel_rms_ci'][1]:.2f}] | {x['ph_baseO_ratio']:.3f} | {x['ph_rms_ratio']:.3f} | "
              f"{x['dla_ratio']:.3f} = {x['ph_proj_ratio']:.3f} x {x['ph_invrms_ratio']:.3f} | {x['dla_ratio']/x['a']:.2f}")
    open(out / "an_ampl.txt", "w").write("\n".join(L) + "\n")


def extract_rho(src, lad, draw):
    """ZP4's rho_ANS(n) (raw O_SUM, hid; point) and its U_hid per tag, for the table and the recompute check."""
    node = src["draw_C"] if draw == "C" else src[lad]["draws"][draw]
    out = {"rho": {}, "U": {}}
    for tag, r in LADDERS[lad]:
        out["rho"][tag] = 1.0 if r == 0 else float(node["rungs"][tag]["rho_ans_hid_raw"]["point"])
        out["U"][tag] = float(node["models"][tag]["U_hid"])
    return out


if __name__ == "__main__":
    main()
