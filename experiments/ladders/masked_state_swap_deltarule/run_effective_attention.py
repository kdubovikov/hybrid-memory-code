"""pub38 ZK4 readout 2 on the hidden arm: exact effective attention of the (Gated) DeltaNet recurrence from the fact tokens to the read position, computed on one clean forward
pass per (item, gap, visibility), no edit, per layer and head; visibility = fact line visible, and fact line hidden from every softmax layer (queries at positions >= the end of the line).
Same decomposition as experiments/ladders/masked_state_swap_pilot/run_effective_attention.py (stored = survival of the write's key direction; used = |a(t, i)| ||v_i||; identity check asserted), generalised to the non-gated delta rule
(alpha = 1; kernel `fused_recurrent_delta_rule`: S_t = (I - beta_t k_t k_t^T) S_{t-1} + beta_t k_t v_t^T, o_t = S_t^T (k^-0.5 q), q and k L2-normalised, beta already sigmoid'ed).
Run: experiments/ladders/masked_state_swap_deltarule/run_effective_attention.py --tag TAG --draw A [--nitems 16].  Outputs results/masked_state_swap_deltarule/ea_<tag>_<draw>.{json,npz}.  Seeds >= 38400 (windows 38700)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import masked_swap as K
from experiments.ladders.masked_state_swap_deltarule import run_swap as MN
from experiments.ladders.masked_state_swap_pilot import run_effective_attention as E37
from hybridmem import softmax_ladder as J
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

CAP = E37.CAP


def install_capture2(mods, fam):
    import torch
    import torch.nn.functional as F
    if fam == "gdn":
        return E37.install_capture(mods)
    import fla.layers.delta_net as DN
    orig = DN.fused_recurrent_delta_rule

    def wrapped(q, k, v, beta, **kw):
        o, st = orig(q=q, k=k, v=v, beta=beta, **kw)
        if CAP["on"]:
            assert kw["use_qk_l2norm_in_kernel"], kw
            assert q.shape[0] == 1 and q.shape[2] == v.shape[2] == beta.shape[2], (q.shape, v.shape, beta.shape)
            qn, kn = F.normalize(q.float(), dim=-1, eps=1e-6), F.normalize(k.float(), dim=-1, eps=1e-6)
            CAP["data"][CAP["cur"]] = dict(q=(qn * q.shape[-1] ** -0.5)[0], k=kn[0], v=v.float()[0], beta=beta.float()[0], alpha=torch.ones_like(beta.float())[0], o_last=o.float()[0, -1])
        return o, st
    DN.fused_recurrent_delta_rule = wrapped
    for l, (mod, kind) in mods.items():
        mod.register_forward_pre_hook(lambda m_, a, kw=None, l=l: CAP.__setitem__("cur", l), with_kwargs=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--draw", default="A", help="comma-separated draws; the model is loaded once"); ap.add_argument("--nitems", type=int, default=16)
    ap.add_argument("--known-dn", default="results/masked_state_swap_deltarule/known_dn.json"); ap.add_argument("--known-gdn", default="results/masked_state_swap_pilot/known_all.json")
    ap.add_argument("--out", default="results/masked_state_swap_deltarule")
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fam = K.MODELS[a.tag][2]
    m, tok, soft, lins, conv = MN.load_model(a.tag)
    ids = J.ids_fn(tok)
    mods = K.lin_modules2(m)
    install_capture2(mods, fam)
    F = J.pool_facts(); SP = J.split_pool(F)
    known = json.load(open(a.known_dn if fam == "dn" else a.known_gdn))["all_known"]
    for draw in a.draw.split(","):
        facts, its = MN.facts_items(tok, ids, F, SP, draw, known, a.nitems, K.SEED)
        di = {"A": 0, "B": 1}[draw]
        gaps = [512]
        arms = ["vis", "hid"]
        rows = []
        arrs = {k: [] for k in ("Wf", "Wc", "Wall", "Sf", "Sc")}
        maxerr = 0.0
        for ii, (f, it) in enumerate(zip(facts, its)):
            for g in gaps:
                full = torch.cat([it["seg1_h"], it["seg2"][g]], 1)
                T = full.shape[1]; t = T - 1
                n0, n1 = it["hid_h"]; nf = n1 - n0
                fact = list(range(n0, n1))
                dist = t - (n0 + n1) / 2
                rng = np.random.default_rng(38700 + 100 * di + ii)
                lo, hi = n1 + 4, t - 16 - nf
                cand = [s for s in range(lo, hi) if 0.8 * dist <= t - (s + nf / 2) <= 1.2 * dist]
                starts = sorted(rng.choice(cand, size=min(8, len(cand)), replace=False)) if len(cand) >= 8 else cand
                wins = [list(range(s, s + nf)) for s in starts]
                per_arm = {}
                for arm in arms:
                    CAP["data"].clear(); CAP["on"] = True
                    with K.hiding([it["hid_h"]] if arm == "hid" else [], None):
                        m(input_ids=full, use_cache=False)
                    CAP["on"] = False
                    H = CAP["data"][lins[0]]["k"].shape[1]
                    Wf = np.zeros((len(lins), H)); Wc = np.zeros_like(Wf); Wall = np.zeros_like(Wf); Sf = np.zeros_like(Wf); Sc = np.zeros_like(Wf)
                    for k_, l in enumerate(lins):
                        a_, Wt, sf, sc, err = E37.layer_readouts(CAP["data"][l], t, fact, wins)
                        if ii == 0:
                            assert err < 1e-3, ("identity", arm, l, err)
                            maxerr = max(maxerr, err)
                        Wf[k_] = Wt[fact].sum(0).cpu().numpy()
                        Wc[k_] = np.mean([Wt[w].sum(0).cpu().numpy() for w in wins], 0)
                        Wall[k_] = Wt[: t + 1].sum(0).cpu().numpy()
                        Sf[k_] = sf.mean(1).cpu().numpy(); Sc[k_] = sc.mean(1).cpu().numpy()
                    per_arm[arm] = (Wf, Wc, Wall, Sf, Sc)
                for k_, nme in enumerate(("Wf", "Wc", "Wall", "Sf", "Sc")):
                    arrs[nme].append(np.stack([per_arm[arm][k_] for arm in arms]))      # [arms, layers, heads]
                rows.append({"item": ii, "subject": f[1], "gap": g, "T": T, "n_windows": len(wins)})
            print(f"[ea {a.tag} {time.time()-t0:.0f}s] item {ii}/{len(facts)}", flush=True)
        meta = {"tag": a.tag, "model": K.MODELS[a.tag][0], "family": fam, "softmax_layers": soft, "layers": lins, "arms": arms, "rows": rows, "identity_max_rel_err_first_item": maxerr,
                "gaps": gaps, "elapsed_s": time.time() - t0}
        np.savez(out / f"ea_{a.tag}_{draw}.npz", **{k: np.array(v) for k, v in arrs.items()})
        json.dump(meta, open(out / f"ea_{a.tag}_{draw}.json", "w"))
        print("done", flush=True)
