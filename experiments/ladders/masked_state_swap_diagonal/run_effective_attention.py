"""pub39 ZL3 readout 2 (stored versus used), descriptive, on the visible arm and with the fact line hidden from every softmax layer, for the m-a-p GLA / HGRN2 / RetNet ladders.
Exact effective attention of a diagonal-decay linear-attention recurrence from the fact tokens to the read position, one clean forward pass per (item, visibility), no edit:
    S_t = D_t S_{t-1} + k_t v_t^T,  o_t = S_t^T (scale q_t),  D_t = diag(exp(g_t))  (GLA: g = logsigmoid(gk_proj)/16, HGRN2: g from the lower-bounded forget gate and k = 1 - exp(g),
    RetNet: g = log(1 - 2^(-5-h)) per head, q and k after rotary; scale = K^-0.5 in the kernels).
The write of token i reaches the read at t as o_t^(i) = a(t, i) v_i,  a(t, i) = (scale q_t)^T (prod_{j=i+1..t} D_j) k_i.
stored(i) = || (prod_{j>i} D_j) k_i || / || k_i ||  (survival of the write);  used W(i) = |a(t, i)| ||v_i||.
Identity check (asserted on the first item, every linear layer, both arms): sum_i a(t, i) v_i equals the kernel output at t, relative error < 1e-3.
Controls: matched windows of the same length in the filler at distance within +-20 % of the fact's, drawn by position only (8 per item).
Run: experiments/ladders/masked_state_swap_diagonal/run_effective_attention.py --tag TAG --draw A,B [--nitems 16] --decision results/masked_state_swap_diagonal/decision_<fam>.json.  Outputs results/masked_state_swap_diagonal/ea_<tag>_<draw>.{json,npz}.  Seeds >= 39300 (windows 39700).
`analyse()` (called by `experiments/ladders/masked_state_swap_diagonal/analyze.py ea`) writes an_ea.{json,txt}."""
from hybridmem import paths
import argparse, json, sys, time
from pathlib import Path
import numpy as np

CAP = {"on": False, "cur": None, "data": {}}
LOGSEED = 39700


def install_capture(m, fam):
    """patch the kernel call of the family's layer module; record q (scaled), k, v, log-decay [T, H, K] and the kernel output at the last position."""
    import torch
    if fam == "gla":
        import fla.layers.gla as MOD
        name = "fused_recurrent_gla"
    elif fam == "hgrn":
        import fla.layers.hgrn2 as MOD
        name = "fused_recurrent_gla"
    else:
        import fla.layers.multiscale_retention as MOD
        name = "fused_recurrent_retention"
    orig = getattr(MOD, name)

    def wrapped(*args, **kw):
        assert not args, "kernel called positionally"
        o, st = orig(**kw)
        if CAP["on"]:
            q, k, v = kw["q"], kw["k"], kw["v"]
            assert q.shape[0] == 1 and q.shape[2] == v.shape[2] == k.shape[2], (q.shape, k.shape, v.shape)
            assert kw.get("scale") is None and kw.get("initial_state") is None
            T, H, Kd = k.shape[1], k.shape[2], k.shape[3]
            if fam == "retnet":
                g = (1 - 2.0 ** (-5.0 - torch.arange(H, dtype=torch.float, device=q.device))).log()[None, :, None].expand(T, H, Kd)
            else:
                g = kw["gk"].float()[0]
            CAP["data"][CAP["cur"]] = dict(q=(q.float() * Kd ** -0.5)[0], k=k.float()[0], v=v.float()[0], g=g, o_last=o.float()[0, -1])
        return o, st
    setattr(MOD, name, wrapped)
    for lay_i, lay in enumerate(m.model.layers):
        if type(lay.attn).__name__ in ("GatedLinearAttention", "HGRN2Attention", "MultiScaleRetention"):
            lay.attn.register_forward_pre_hook(lambda mod_, a, kw=None, i=lay_i: CAP.__setitem__("cur", i), with_kwargs=False)


def layer_readouts(d, t, fact, wins):
    """d = captured tensors of one layer ([T, H, *]); read position t.  Returns a [T, H], W [T, H], surv_fact [H, n_f], surv_ctrl [H, n_c], identity error."""
    import torch
    q, k, v, g = d["q"], d["k"], d["v"], d["g"]
    T, H, Kd = k.shape
    qt = q[t].clone()                                         # [H, K]
    a = torch.zeros(T, H, device=k.device)
    for j in range(t, -1, -1):
        a[j] = (k[j] * qt).sum(-1)
        qt = qt * g[j].exp()                                  # step j's decay acts on every older write
    vn = v.norm(dim=-1)
    Wt = a.abs() * vn
    o_rec = torch.einsum("th,thd->hd", a[: t + 1], v[: t + 1])
    err = float((o_rec - d["o_last"]).norm() / d["o_last"].norm().clamp_min(1e-9))
    P = torch.tensor(list(fact) + [p for w in wins for p in w], device=k.device)
    V = k[P].permute(1, 0, 2).contiguous()                    # [H, n, K]
    n0 = V.norm(dim=-1).clamp_min(1e-12)
    for j in range(int(P.min()) + 1, t + 1):
        act = (P < j)[None, :, None]
        V = torch.where(act, V * g[j].exp()[:, None, :], V)
    sv = V.norm(dim=-1) / n0
    return a, Wt, sv[:, : len(fact)], sv[:, len(fact):], err


def run():
    import torch
    from hybridmem import masked_swap_diagonal as L
    from experiments.ladders.masked_state_swap_diagonal import run_swap as MN
    from hybridmem import masked_swap as K
    from hybridmem import softmax_ladder as J
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True); ap.add_argument("--draw", default="A", help="comma-separated draws; the model is loaded once"); ap.add_argument("--nitems", type=int, default=16)
    ap.add_argument("--decision", required=True); ap.add_argument("--out", default="results/masked_state_swap_diagonal")
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    t0 = time.time()
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    fam = L.MODELS[a.tag][2]
    m, tok, soft, lins, rep = L.load_model(a.tag)
    ids = J.ids_fn(tok)
    pad = L.newline_ids(tok)
    install_capture(m, "retnet" if fam == "ret" else fam)
    F = J.pool_facts(); SP = J.split_pool(F)
    dec = json.load(open(a.decision))
    known = json.load(open(dec["known"]))["all_known"]
    for draw in a.draw.split(","):
        facts, its, pads = MN.facts_items(tok, ids, F, SP, draw, known, a.nitems, [512], pad)
        di = {"A": 0, "B": 1}[draw]
        arms = ["vis", "hid"]
        rows = []
        arrs = {k: [] for k in ("Wf", "Wc", "Wall", "Sf", "Sc")}
        maxerr = 0.0
        g = 512
        for ii, (f, it) in enumerate(zip(facts, its)):
            full = torch.cat([it["seg1_h"], it["seg2"][g]], 1)
            T = full.shape[1]; t = T - 1
            n0, n1 = it["hid_h"]; nf = n1 - n0
            fact = list(range(n0, n1))
            dist = t - (n0 + n1) / 2
            rng = np.random.default_rng(LOGSEED + 100 * di + ii)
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
                    a_, Wt, sf, sc, err = layer_readouts(CAP["data"][l], t, fact, wins)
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
            print(f"[ea {a.tag} {draw} {time.time()-t0:.0f}s] item {ii}/{len(facts)}", flush=True)
        meta = {"tag": a.tag, "model": L.MODELS[a.tag][0], "family": fam, "softmax_layers": soft, "layers": lins, "arms": arms, "rows": rows, "identity_max_rel_err_first_item": maxerr,
                "gaps": [g], "pads": pads, "elapsed_s": time.time() - t0}
        np.savez(out / f"ea_{a.tag}_{draw}.npz", **{k: np.array(v) for k, v in arrs.items()})
        json.dump(meta, open(out / f"ea_{a.tag}_{draw}.json", "w"))
    print("done", flush=True)


def analyse():
    from hybridmem import masked_swap_diagonal as L
    OUT = paths.RESULTS / "masked_state_swap_diagonal"
    rng_seed = 39399 + 5
    lines = []

    def p(*a):
        s = " ".join(str(x) for x in a); print(s); lines.append(s)
    rows_out = {}
    for fam, tags in L.LADDERS.items():
        for t in tags:
            for d in ("A", "B"):
                f = OUT / f"ea_{t}_{d}.json"
                if not f.exists():
                    continue
                meta = json.load(open(f)); z = np.load(OUT / f"ea_{t}_{d}.npz")
                Wf, Wc, Sf, Wall = z["Wf"], z["Wc"], z["Sf"], z["Wall"]          # [items, arms, layers, heads]
                n = Wf.shape[0]
                idx = np.random.default_rng(rng_seed).integers(0, n, size=(1000, n))
                for ai, arm in enumerate(meta["arms"]):
                    enr = float(Wf[:, ai].sum() / Wc[:, ai].sum())
                    bs = np.array([Wf[ii, ai].sum() / Wc[ii, ai].sum() for ii in idx])
                    surv = float(Sf[:, ai].mean()); alive = float((Sf[:, ai] >= 0.1).mean()); share = float(Wf[:, ai].sum() / Wall[:, ai].sum())
                    rows_out[f"{t}|{d}|{arm}"] = {"enrichment": round(enr, 3), "enrichment_ci": [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], "survival": round(surv, 4),
                                                 "alive_share": round(alive, 3), "fact_share": round(share, 4), "identity_err": meta["identity_max_rel_err_first_item"], "n_items": n}
    p("model|draw|arm: enrichment [CI], survival, alive share (>= 0.1), fact share")
    for k, v in rows_out.items():
        p(k, v)
    scored = None
    try:
        scored = json.load(open(OUT / "an_scored.json"))["families"]
    except Exception:
        pass
    for fam, tags in L.LADDERS.items():
        for d in ("A", "B"):
            pure = rows_out.get(f"{tags[0]}|{d}|hid")
            for t in tags:
                a_, b_ = rows_out.get(f"{t}|{d}|vis"), rows_out.get(f"{t}|{d}|hid")
                if a_ and b_:
                    rel = f"  vs pure (hidden arm): enrichment {b_['enrichment'] / pure['enrichment']:.2f} survival {b_['survival'] / pure['survival']:.2f} fact share {b_['fact_share'] / pure['fact_share']:.2f}" if pure else ""
                    p(f"{t} {d}: hidden/visible enrichment {b_['enrichment'] / a_['enrichment']:.3f}  survival hidden/visible {b_['survival'] / a_['survival']:.3f}{rel}")
        if scored and fam in scored and "R_pooled" in scored[fam]:
            p(f"{fam}: pooled usable swap effect R (facts, hidden arm) {scored[fam]['R_pooled']}")
    json.dump(rows_out, open(OUT / "an_ea.json", "w"), indent=1)
    (OUT / "an_ea.txt").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    run()
