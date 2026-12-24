"""pub46 RV1 check B driver (GPU job, one model per job): ZK4 draw-A facts items, masked arm, donor S / C / S+C with their random controls.
Asserted checks ([record pub46_RV1, not released] B.2): ZK4's (segmented = plain, lambda = 1, empty hide, pure hid = vis); no-op parity of the C and S+C writes; reproduction of
ZK4's saved draw-A margins for hid_id / sw / rsw / rswm; pure models: hid_swSC = vis_dist.  Outputs <out>/conv_<tag>_A.{npz,json}.  Seeds: items 38400 (ZK4), S tensors
38400 + 5000 * (draw index + 1) + item (ZK4), C tensors 46100 + 5000 * (draw index + 1) + item."""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import masked_swap as K
from experiments.ladders.masked_state_swap_deltarule import run_swap as MN
from hybridmem import softmax_ladder as J
from experiments.ladders.amplitude_and_conv_checks import conv_window_lib as CL

TOL_REPRO, TOL_NOOP, TOL_PURE_SC = 0.05, 0.05, 0.05


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--draw", default="A"); ap.add_argument("--nmax", type=int, default=32)
    ap.add_argument("--out", default="results/amplitude_and_conv_checks"); ap.add_argument("--zk4", default=str(Path("results/masked_state_swap_deltarule")))
    ap.add_argument("--known-dn", default="results/masked_state_swap_deltarule/known_dn.json"); ap.add_argument("--known-gdn", default="results/masked_state_swap_pilot/known_all.json")
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    log = lambda s: print(f"[rv1 conv {a.tag} {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m, tok, soft, lins, conv = MN.load_model(a.tag)
    mods = K.lin_modules2(m)
    heads = {l: int(mods[l][0].num_heads) for l in lins}
    W_ = int(m.config.conv_size)
    assert m.config.use_short_conv, "model has no short convolution"
    ids = J.ids_fn(tok)
    F = J.pool_facts(); SP = J.split_pool(F)
    fam = K.MODELS[a.tag][2]
    known = json.load(open(a.known_dn if fam == "dn" else a.known_gdn))["all_known"]
    facts, its = MN.facts_items(tok, ids, F, SP, a.draw, known, a.nmax, K.SEED)
    di = {"A": 0, "B": 1}[a.draw]
    gaps = K.GAPS_F
    cn = CL.cond_names()
    from hybridmem import state_interpolation as W2
    c0 = W2.feed(m, its[0]["seg1_h"])[1]
    shp = [tuple(t.shape) for t in CL.get_C(c0, lins[0])]
    del c0
    log(f"softmax {soft}, linear {len(lins)}, conv backend {conv}, conv size {W_}, heads {set(heads.values())}, conv buffer shapes {shp}")
    LG, DN, SC, D0, DC0, chks = [], [], [], [], [], []
    for ii, it in enumerate(its):
        lg, dn, sc, d0, dc0, chk = CL.cond_item_sc(m, lins, heads, W_, it, gaps, K.SEED + 5000 * (di + 1) + ii, CL.SEED_C + 5000 * (di + 1) + ii, K.readout_fact)
        if ii < 6:
            chk["plain_vs_seg"] = MN.plain_check_fact(m, it, lg, cn, gaps)
        LG.append(lg); DN.append(dn); SC.append(sc); D0.append(d0); DC0.append(dc0); chks.append(chk)
        if ii % 8 == 0:
            log(f"item {ii}/{len(its)} chk {chk}")
    LG = np.array(LG)
    marg = LG[..., 0] - LG[..., 1]                                                   # [items, gaps, conds]
    checks = dict(plain_vs_seg_max=max(c["plain_vs_seg"] for c in chks if "plain_vs_seg" in c), lam1_max=max(c["lam1"] for c in chks),
                  empty_hide_max=max(c["empty_hide"] for c in chks), hid_vs_vis_max=max(c["hid_vs_vis"] for c in chks),
                  noop_C_max=max(c["noop_C"] for c in chks), noop_SC_max=max(c["noop_SC"] for c in chks))
    # reproduction of ZK4's saved draw-A margins
    z = np.load(Path(a.zk4) / f"facts_{a.tag}_{a.draw}.npz"); zm = json.load(open(Path(a.zk4) / f"facts_{a.tag}_{a.draw}.json"))
    assert [x["subject"] for x in zm["items"]] == [f[1] for f in facts], "item list differs from ZK4"
    zmar = z["LG"][..., 0] - z["LG"][..., 1]
    rep = {}
    for c in ("hid_id", "hid_sw", "hid_rsw", "hid_rswm"):
        rep[c] = float(np.abs(marg[:, :, cn.index(c)] - zmar[:, :, zm["conds"].index(c)]).max())
    checks["repro_zk4"] = rep
    if not soft:
        checks["pure_swSC_vs_dist"] = float(np.abs(marg[:, :, cn.index("hid_swSC")] - marg[:, :, cn.index("vis_dist")]).max())
    log(f"checks {checks}")
    ok = (checks["plain_vs_seg_max"] < 0.25 and checks["lam1_max"] < 0.05 and checks["empty_hide_max"] < 1e-5 and checks["noop_C_max"] < TOL_NOOP
          and checks["noop_SC_max"] < TOL_NOOP and max(rep.values()) < TOL_REPRO and (soft or (checks["hid_vs_vis_max"] < 1e-3 and checks["pure_swSC_vs_dist"] < TOL_PURE_SC)))
    meta = dict(tag=a.tag, model=K.MODELS[a.tag][0], family=fam, softmax_layers=soft, n_linear=len(lins), conv_backend=conv, conv_size=W_, draw=a.draw, conds=cn, gaps=gaps,
                read=K.READ_F, items=[{k: it[k] for k in ("subject", "rel", "true", "cf", "dist_subject", "dist_ans")} for it in its], n_items=len(its), checks=checks,
                checks_pass=bool(ok), elapsed_s=time.time() - t0)
    np.savez(out / f"conv_{a.tag}_{a.draw}.npz", LG=LG, DN=np.array(DN), SC=np.array(SC), D0=np.array(D0), DC0=np.array(DC0))
    json.dump(meta, open(out / f"conv_{a.tag}_{a.draw}.json", "w"), indent=1)
    assert ok, checks
    log("done")
    del m; gc.collect(); torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
