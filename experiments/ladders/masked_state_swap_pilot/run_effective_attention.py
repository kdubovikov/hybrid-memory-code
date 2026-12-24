"""pub37 ZJ3 readout 2 (methods check): exact effective attention of the Gated DeltaNet recurrence from the fact tokens to the read position,
computed on ONE clean forward pass per (item, gap), no edit, per layer and head.  Separates "stored" (the write survives in the state) from "used" (the read at the question picks it up).

Update form read from the fla kernel (fused_recurrent_gated_delta_rule_fwd_kernel, `state_v_first=True`):  h <- alpha h;  v' = beta (v - h^T k);  h <- h + k v'^T,  i.e.
   S_t = A_t S_{t-1} + beta_t k_t v_t^T,   A_t = alpha_t (I - beta_t k_t k_t^T)  (symmetric),   o_t = S_t^T q_t   (q scaled by dk^-0.5, q and k L2-normalised,
   beta = sigmoid(raw) (x2 if allow_neg_eigval), alpha = exp(-exp(A_log) softplus(a_raw + dt_bias))).
The write of token i reaches the read at t as  o_t^(i) = a(t, i) v_i,  a(t, i) = beta_i k_i^T qtilde(t -> i),  qtilde(t -> i) = A_{i+1} ... A_t q_t   (A_t applied first).
Stored: surv(i) = || A_t ... A_{i+1} k_i ||  (k_i is unit norm), the factor by which the write's key direction is attenuated by the decays and erases of all later tokens.
Used:   W(i) = |a(t, i)| ||v_i||, the norm of the write's contribution to the pre-norm layer output at t.
Identity check (asserted): sum_i a(t, i) v_i equals the kernel's own output at t (relative error < 1e-3) in every layer of the first (item, gap).
Controls: matched windows of the same length in the filler at distance within +-20 % of the fact's, drawn by position only (never by the readouts); 8 windows per (item, gap).
Run: experiments/ladders/masked_state_swap_pilot/run_effective_attention.py --model NAME --tag TAG [--draw A] [--nitems 16]. Outputs results/masked_state_swap_pilot/ea_<tag>_<draw>.{json,npz}.  Seeds >= 37300 (windows 37700)."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
from hybridmem import softmax_ladder as J
from hybridmem import research_models as Z
from hybridmem import state_interpolation as W

CAP = {"on": False, "cur": None, "data": {}}


def install_capture(mods):
    import torch
    import torch.nn.functional as F
    import fla.layers.gated_deltanet as GD
    orig = GD.fused_recurrent_gated_delta_rule

    def wrapped(q, k, v, g, beta, **kw):
        o, st = orig(q=q, k=k, v=v, g=g, beta=beta, **kw)
        if CAP["on"]:
            assert kw["use_qk_l2norm_in_kernel"] and kw["use_beta_sigmoid_in_kernel"] and kw["use_gate_in_kernel"] and kw["state_v_first"], kw
            assert q.shape[0] == 1 and q.shape[2] == v.shape[2] == beta.shape[2], (q.shape, v.shape, beta.shape)
            qn, kn = F.normalize(q.float(), dim=-1, eps=1e-6), F.normalize(k.float(), dim=-1, eps=1e-6)
            b = torch.sigmoid(beta.float()) * (2.0 if kw["allow_neg_eigval"] else 1.0)
            gg = -kw["A_log"].float().exp() * F.softplus(g.float() + kw["dt_bias"].float())
            CAP["data"][CAP["cur"]] = dict(q=(qn * q.shape[-1] ** -0.5)[0], k=kn[0], v=v.float()[0], beta=b[0], alpha=gg.exp()[0], o_last=o.float()[0, -1])
        return o, st
    GD.fused_recurrent_gated_delta_rule = wrapped
    for l, (mod, kind) in mods.items():
        mod.register_forward_pre_hook(lambda m_, a, kw=None, l=l: CAP.__setitem__("cur", l), with_kwargs=False)


def layer_readouts(d, t, fact, wins):
    """d = captured tensors of one layer ([T, H, *]); read position t.  Returns a [T, H], W [T, H], surv_fact [H, n_f], surv_ctrl [H, n_c], identity error."""
    import torch
    q, k, v, beta, alpha = d["q"], d["k"], d["v"], d["beta"], d["alpha"]
    T, H, dk = k.shape
    qt = q[t].clone()                                         # [H, dk]
    a = torch.zeros(T, H, device=k.device)
    for j in range(t, -1, -1):
        dot = (k[j] * qt).sum(-1)
        a[j] = beta[j] * dot
        qt = alpha[j][:, None] * (qt - beta[j][:, None] * k[j] * dot[:, None])
    vn = v.norm(dim=-1)                                       # [T, H]
    Wt = a.abs() * vn
    o_rec = torch.einsum("th,thd->hd", a[: t + 1], v[: t + 1])
    err = float((o_rec - d["o_last"]).norm() / d["o_last"].norm().clamp_min(1e-9))
    P = torch.tensor(list(fact) + [p for w in wins for p in w], device=k.device)
    V = k[P].permute(1, 0, 2).contiguous()                    # [H, n, dk], unit norm
    for j in range(int(P.min()) + 1, t + 1):
        act = (P < j)[None, :, None]
        dot = (V * k[j][:, None, :]).sum(-1, keepdim=True)
        V = torch.where(act, alpha[j][:, None, None] * (V - beta[j][:, None, None] * k[j][:, None, :] * dot), V)
    sv = V.norm(dim=-1)                                       # [H, n]
    return a, Wt, sv[:, : len(fact)], sv[:, len(fact):], err


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--draw", default="A"); ap.add_argument("--nitems", type=int, default=16)
    ap.add_argument("--known", default="results/masked_state_swap_pilot/known_all.json"); ap.add_argument("--out", default="results/masked_state_swap_pilot")
    a = ap.parse_args()
    import torch
    torch.set_grad_enabled(False)
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    m, tok = Z.load(a.model)
    J.install_attend()
    ids = J.ids_fn(tok)
    mods = W.lin_modules(m); lins = sorted(mods)
    install_capture(mods)
    F = J.pool_facts(); SP = J.split_pool(F)
    demos0 = J.known_demos(tok)
    mask, ns, rho_s, rho_all = J.slow_mask(m, mods, lins, tok, ids, SP["cal"], F, demos0)
    ok = {tuple(x) for x in json.load(open(a.known))["all_known"]}
    facts = [f for f in SP[a.draw] if (f[0], f[1]) in ok][: a.nitems]
    di = {"A": 0, "B": 1}[a.draw]
    rd = np.random.default_rng(J.SEED + 100 * (di + 1)); demos = W.demo_texts(tok, rd)
    gaps = [512, 1024]
    rows = []
    arrs = {"Wf": [], "Wc": [], "Wall": [], "Sf": [], "Sc": []}
    maxerr = 0.0
    for ii, f in enumerate(facts):
        it = J.build_item(tok, ids, F, f, np.random.default_rng(J.SEED + 1000 * (di + 1) + ii), demos, J.GAPS)
        for g in gaps:
            full = torch.cat([it["seg1_h"], it["seg2"][g]], 1)
            T = full.shape[1]; t = T - 1
            n0, n1 = it["hid_h"]; nf = n1 - n0
            fact = list(range(n0, n1))
            dist = t - (n0 + n1) / 2
            rng = np.random.default_rng(37700 + 100 * di + 10 * ii + gaps.index(g))
            lo, hi = n1 + 4, t - 16 - nf
            cand = [s for s in range(lo, hi) if 0.8 * dist <= t - (s + nf / 2) <= 1.2 * dist]
            starts = sorted(rng.choice(cand, size=min(8, len(cand)), replace=False)) if len(cand) >= 8 else cand
            wins = [list(range(s, s + nf)) for s in starts]
            CAP["data"].clear(); CAP["on"] = True
            m(input_ids=full, use_cache=False)
            CAP["on"] = False
            Wf = np.zeros((len(lins), 8)); Wc = np.zeros_like(Wf); Wall = np.zeros_like(Wf); Sf = np.zeros_like(Wf); Sc = np.zeros_like(Wf)
            for k_, l in enumerate(lins):
                a_, Wt, sf, sc, err = layer_readouts(CAP["data"][l], t, fact, wins)
                if ii == 0 and g == gaps[0]:
                    assert err < 1e-3, ("identity", l, err)
                maxerr = max(maxerr, err) if (ii == 0 and g == gaps[0]) else maxerr
                Wf[k_] = Wt[fact].sum(0).cpu().numpy()
                Wc[k_] = np.mean([Wt[w].sum(0).cpu().numpy() for w in wins], 0)
                Wall[k_] = Wt[: t + 1].sum(0).cpu().numpy()
                Sf[k_] = sf.mean(1).cpu().numpy(); Sc[k_] = sc.mean(1).cpu().numpy()
            for nme, x in zip(("Wf", "Wc", "Wall", "Sf", "Sc"), (Wf, Wc, Wall, Sf, Sc)):
                arrs[nme].append(x)
            rows.append({"item": ii, "subject": f[1], "gap": g, "T": T, "n_windows": len(wins)})
        print(f"[ea {a.tag} {time.time()-t0:.0f}s] item {ii}/{len(facts)}", flush=True)
    meta = {"tag": a.tag, "model": a.model, "layers": lins, "n_slow": ns, "slow_mask": {str(l): mask[l].int().tolist() for l in lins}, "rows": rows,
            "identity_max_rel_err_first_item": maxerr, "gaps": gaps, "elapsed_s": time.time() - t0}
    np.savez(out / f"ea_{a.tag}_{a.draw}.npz", **{k: np.array(v) for k, v in arrs.items()})
    json.dump(meta, open(out / f"ea_{a.tag}_{a.draw}.json", "w"))
    print("done", flush=True)
