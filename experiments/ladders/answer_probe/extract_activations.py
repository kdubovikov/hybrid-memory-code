"""pub43 ZP4 extraction (GPU): for each model of an m-a-p ladder and each draw, run every item in four arms and save the last-position activations.
Arms (index): 0 F_vis (fact line visible), 1 F_hid (fact line hidden from queries at later positions in every softmax layer), 2 N_vis, 3 N_hid (neutral line).
Per run, at the LAST token of the prompt (the read position of the question):
  attn[l]   token-mixer output of block l (after o_proj; the layer's contribution to the residual stream) for all 24 layers (linear layers: the read output o_t),
  resid[l]  residual stream after block l,
  logits    first-piece logits of the 8 written-answer candidates of the draw, the true answer, argmax id, logsumexp.
Identity checks (every model; asserted): block_out - block_in = attn + mlp (relative error < 1e-3, first 6 items, all arms); the full forward equals the validated segmented run
(cache + hiding as in ZK4, |dlogit| < 0.25, first 3 items, F_vis and F_hid); in the pure model hid = vis for activations and logits (< 1e-3); in a hybrid hiding changes the logits (> 1e-3).
Run: experiments/ladders/answer_probe/extract_activations.py --tag g13,h241,... --draw A,B --design results/answer_probe/design.json --out results/answer_probe/acts [--nmax N]
Outputs <out>/<tag>_<draw>.npz (attn, resid, cand, ci_lg, ti_lg, amax, lse; items in data.item_list order) and <out>/<tag>_<draw>.json (meta + checks).  Seeds >= 43400."""
import argparse, gc, json, sys, time
from pathlib import Path
import numpy as np
from experiments.ladders.answer_probe import design as D
from hybridmem import masked_swap as K
from experiments.ladders.masked_state_swap_deltarule import run_swap as MN
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

ARMS = ["F_vis", "F_hid", "N_vis", "N_hid"]
CAP = {}


def install_hooks(m):
    hs = []
    for l, lay in enumerate(m.model.layers):
        def a_hook(mod, inp, out, l=l):
            o = out[0] if isinstance(out, tuple) else out
            CAP["attn"][l] = o[0, -1].detach().float().clone()

        def m_hook(mod, inp, out, l=l):
            o = out[0] if isinstance(out, tuple) else out
            CAP["mlp"][l] = o[0, -1].detach().float().clone()

        def b_pre(mod, args, kwargs, l=l):
            h = args[0] if args else kwargs["hidden_states"]
            CAP["bin"][l] = h[0, -1].detach().float().clone()

        def b_post(mod, inp, out, l=l):
            o = out[0] if isinstance(out, tuple) else out
            CAP["bout"][l] = o[0, -1].detach().float().clone()
        hs.append(lay.attn.register_forward_hook(a_hook))
        hs.append(lay.mlp.register_forward_hook(m_hook))
        hs.append(lay.register_forward_pre_hook(b_pre, with_kwargs=True))
        hs.append(lay.register_forward_hook(b_post))
    return hs


def fwd(m, ids, hide):
    import torch
    for k in ("attn", "mlp", "bin", "bout"):
        CAP[k] = {}
    with K.hiding([hide] if hide else []):
        lg = Z.last_logits(m, ids)
    return lg


def stack(k, n=24):
    import torch
    return torch.stack([CAP[k][l] for l in range(n)])


def run_model(tag, draws, design, out, nmax, log):
    import torch
    torch.set_grad_enabled(False)
    m, tok, soft, lins, conv = MN.load_model(tag)
    hooks = install_hooks(m)
    meta = dict(tag=tag, model=K.MODELS[tag][0], softmax_layers=soft, n_linear=len(lins), conv_backend=conv, checks={})
    log(f"{tag}: softmax {soft}, linear {len(lins)}, conv {conv}")
    for draw in draws:
        t0 = time.time()
        its = D.build_items(tok, design, draw)
        if nmax:
            its = its[:nmax]
        n = len(its)
        C = D.NC[draw]
        attn = np.zeros((n, 4, 24, 2048), np.float32)
        resid = np.zeros((n, 4, 24, 2048), np.float32)
        cand = np.zeros((n, 4, C), np.float32)
        ci_lg = np.zeros((n, 4), np.float32); ti_lg = np.zeros((n, 4), np.float32); amax = np.zeros((n, 4), np.int64); lse = np.zeros((n, 4), np.float32)
        chk = dict(identity_max=0.0, plain_vs_seg_max=0.0, pure_hid_vs_vis_act=0.0, pure_hid_vs_vis_logit=0.0, hide_changes_logits_min=1e9)
        for k, it in enumerate(its):
            logs = {}
            for a, (arm, seg1, hide) in enumerate([("F_vis", it["seg1_F"], None), ("F_hid", it["seg1_F"], it["hid"]), ("N_vis", it["seg1_N"], None), ("N_hid", it["seg1_N"], it["hid"])]):
                ids = torch.cat([seg1, it["seg2"]], 1)
                lg = fwd(m, ids, hide)
                logs[arm] = lg
                attn[k, a] = stack("attn").cpu().numpy()
                resid[k, a] = stack("bout").cpu().numpy()
                if k < 6:
                    for l in range(24):
                        d = CAP["bout"][l] - CAP["bin"][l]
                        e = float((d - CAP["attn"][l] - CAP["mlp"][l]).norm() / d.norm().clamp_min(1e-9))
                        chk["identity_max"] = max(chk["identity_max"], e)
                cand[k, a] = lg[torch.tensor(it["cand_tok"], device=lg.device)].cpu().numpy()
                ci_lg[k, a] = float(lg[it["ci_tok"]]); ti_lg[k, a] = float(lg[it["ti_tok"]]); amax[k, a] = int(lg.argmax()); lse[k, a] = float(torch.logsumexp(lg, 0))
                if k < 3 and arm in ("F_vis", "F_hid"):
                    ch = W.feed(m, seg1)[1]
                    ref = K.run_seg2(m, ch, it["seg2"], [hide] if hide else [], None)[0]
                    chk["plain_vs_seg_max"] = max(chk["plain_vs_seg_max"], float((ref - lg).abs().max()))
            if not soft:
                for a0, a1 in ((0, 1), (2, 3)):
                    chk["pure_hid_vs_vis_act"] = max(chk["pure_hid_vs_vis_act"], float(np.abs(attn[k, a0] - attn[k, a1]).max()), float(np.abs(resid[k, a0] - resid[k, a1]).max() / max(1.0, float(np.abs(resid[k, a0]).max()))))
                chk["pure_hid_vs_vis_logit"] = max(chk["pure_hid_vs_vis_logit"], float((logs["F_vis"] - logs["F_hid"]).abs().max()))
            elif k < 6:
                chk["hide_changes_logits_min"] = min(chk["hide_changes_logits_min"], float((logs["F_vis"] - logs["F_hid"]).abs().max()))
            if k % 32 == 0:
                log(f"{tag} {draw} item {k}/{n} ({time.time()-t0:.0f}s)")
        assert chk["identity_max"] < 1e-3 and chk["plain_vs_seg_max"] < 0.25, chk
        if not soft:
            assert chk["pure_hid_vs_vis_act"] < 1e-3 and chk["pure_hid_vs_vis_logit"] < 1e-3, chk
        else:
            assert chk["hide_changes_logits_min"] > 1e-3, chk
        meta["checks"][draw] = chk
        log(f"{tag} {draw} checks {chk}")
        np.savez(out / f"{tag}_{draw}.npz", attn=attn, resid=resid, cand=cand, ci_lg=ci_lg, ti_lg=ti_lg, amax=amax, lse=lse)
        meta[f"elapsed_{draw}"] = time.time() - t0
        json.dump(dict(meta, arms=ARMS, n_items=n, draws=draws), open(out / f"{tag}_{draw}.json", "w"), indent=1)
    for h in hooks:
        h.remove()
    del m
    gc.collect(); torch.cuda.empty_cache()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--draw", default="A,B"); ap.add_argument("--design", default="results/answer_probe/design.json")
    ap.add_argument("--out", default="results/answer_probe/acts"); ap.add_argument("--nmax", type=int, default=0)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    design = json.load(open(a.design))
    t0 = time.time()
    log = lambda s: print(f"[zp4 {time.time()-t0:.0f}s] {s}", flush=True)  # noqa: E731
    for tag in a.tag.split(","):
        run_model(tag, a.draw.split(","), design, out, a.nmax, log)
    log("done")


if __name__ == "__main__":
    main()
