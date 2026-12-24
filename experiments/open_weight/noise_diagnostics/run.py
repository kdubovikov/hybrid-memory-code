"""NS (wave 47): why does norm-matched Gaussian noise in the recurrent state S empty Qwen3.5 generations and not Olmo-Hybrid's?  Cards: [record, not released];
log: [record NS, not released].  Cluster only.  Extended copy of experiments/open_weight/generation_patching/run.py (plumbing unchanged: left-padded prefill, 2-d mask, explicit positions,
plain HF cache, fla kernels, chat template, greedy).  Language task only.

State layout (asserted in every job, see `orientation()`): S = cache.layers[l].recurrent_states[0], shape [B, Hv, dk, dv]; the read is o = S^T q (sum over the dk axis),
so the KEY side is axis -2 (rows) and the VALUE side axis -1 (columns).  Per row / layer / head, d = S_N - S_H (neutral minus host, end of context).

Arms (all S only, all 24 linear layers unless banded; C and KV untouched; delta added to S_H, then rescaled per head to scale * ||d||_F):
  NS d | neg -d | xitem d of row (i+1) mod B | rotK Qk d | rotV d Qv | rotKV Qk d Qv (Qk, Qv Haar per row / head) | gauss G (= H2H rN_S) |
  gK_in P_K G, gK_out (I - P_K) G | gV_in G P_V, gV_out G (I - P_V)   with P_K / P_V the projector on the top-r left / right singular vectors of S_H,
  r = smallest rank holding 90 % of ||S_H||_F^2 | band_{lo,mid,hi}: gauss on one third of the linear layers (by depth) | loo_*: gauss on the other two thirds.
Common random numbers: the same G for gauss, gK_in/out, gV_in/out and the band arms, the same G at both scales (per layer seed), so in/out and the bands are exact
decompositions of the gauss tensor.  Readouts per arm and row: generated text (48 tokens), first-step KL(full || arm) and EOS probability.
NS1 (forward-only) per item, layer, head: rho, stable ranks, subspace energy shares, read-through over the first 8 decode positions of the host run.
Modes: par (4 items x 1 question, 8 tokens, unscored, identity checks), d1, d2."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L
from experiments.open_weight.noise_diagnostics import prompts as D
Z = L.Z

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", required=True, choices=["par", "d1", "d2"])
ap.add_argument("--nlang", type=int, default=20)
ap.add_argument("--keep", default=None, help="H2H keep_<tag>.json (language keep set; results/generation_patching/keep_<tag>.json)")
ap.add_argument("--olmo_scale", type=float, default=0.0, help="NS1 conditional arm: gauss at this scale (only if > 0)")
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
FAM = L.family(a.model)
L.install(FAM, "fla")
m, tok = L.load(a.model)
LS = L.lin_layers(m)
dev = "cuda"
if FAM == "qwen":
    OPEN, CLOSE = Z.USER_OPEN, Z.SUFFIX_CLOSE
else:
    _s = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=True)
    OPEN, CLOSE = _s.split("@@@")
EOS = {tok.eos_token_id}
for t in ("<|im_end|>", "<|endoftext|>"):
    i = tok.convert_tokens_to_ids(t)
    if i is not None and i != tok.unk_token_id:
        EOS.add(i)
EOSL = sorted(EOS)
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
print("loaded", a.model, FAM, "lin", len(LS), torch.cuda.get_device_name(0), "sec", round(time.time() - t0), "EOS", EOSL, flush=True)
out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
R = {"mode": a.mode, "model": a.model, "family": FAM, "open": OPEN, "close": CLOSE, "eos": EOSL, "lin": LS, "tasks": {}}
SPLIT = "d1" if a.mode == "par" else a.mode
SEED = {"d1": 47100, "d2": 48100}[SPLIT]          # random tensors (47100+; d2 offset by 1000)
BANDS = {k: [int(x) for x in v] for k, v in zip(("lo", "mid", "hi"), np.array_split(np.array(LS), 3))}
R["bands"] = BANDS


def save():
    out_path.write_text(json.dumps(R, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------ query capture (read-through, NS1.4)
MOD = Z.QM if FAM == "qwen" else L.OM
_rec = MOD.torch_recurrent_gated_delta_rule
QCAP = {"on": False, "layer": None, "buf": {}}


def _rec_wrap(query, key, value, *args, **kw):
    if QCAP["on"]:
        QCAP["buf"].setdefault(QCAP["layer"], []).append(query[:, -1].detach().float().clone())     # [B, Hv, dk] (after repeat_interleave, before l2norm)
    return _rec(query, key, value, *args, **kw)


MOD.torch_recurrent_gated_delta_rule = _rec_wrap
LINMOD = {}
for _n, _mod in m.named_modules():
    if type(_mod).__name__.endswith("GatedDeltaNet"):
        LINMOD[_mod.layer_idx] = _mod
        _mod.register_forward_pre_hook(lambda mod, args: QCAP.__setitem__("layer", mod.layer_idx))
assert sorted(LINMOD) == LS, (sorted(LINMOD), LS)
_m0 = LINMOD[LS[0]]
HV, DK, DV = _m0.num_v_heads, _m0.head_k_dim, _m0.head_v_dim


@torch.no_grad()
def orientation():
    """S axis check against the model's own recurrent kernel (the one used at decode): with beta = 0 and g = 0 the state is unchanged and the output is the read.
    Returns the relative error of o = S^T q_hat (query on the dk axis) and of the transposed alternative."""
    g = torch.Generator(device=dev).manual_seed(47001)
    q = torch.randn(2, 1, HV, DK, device=dev, generator=g)
    k = torch.randn(2, 1, HV, DK, device=dev, generator=g)
    v = torch.randn(2, 1, HV, DV, device=dev, generator=g)
    S0 = torch.randn(2, HV, DK, DV, device=dev, generator=g)
    o, S1 = _rec(q, k, v, g=torch.zeros(2, 1, HV, device=dev), beta=torch.zeros(2, 1, HV, device=dev), initial_state=S0.clone(), output_final_state=True, use_qk_l2norm_in_kernel=True)
    qh = q[:, 0] / q[:, 0].norm(dim=-1, keepdim=True) / DK ** 0.5
    ok_ = torch.einsum("bhk,bhkv->bhv", qh, S0)
    e_k = ((o[:, 0].float() - ok_).norm() / ok_.norm()).item()
    e_alt = None
    if DK == DV:
        alt = torch.einsum("bhv,bhkv->bhk", qh, S0)                     # query on the dv axis
        e_alt = ((o[:, 0].float() - alt).norm() / alt.norm()).item()
    e_state = ((S1.float() - S0).norm() / S0.norm()).item()
    return dict(err_query_on_dk=e_k, err_query_on_dv=e_alt, state_unchanged=e_state, shape_S=[HV, DK, DV], kernel=getattr(_rec, "__name__", str(_rec)))


# ------------------------------------------------------------------------------------------------------------ plumbing (as H2H)
@torch.no_grad()
def prefill(texts):
    id_lists = [tok(OPEN + t, add_special_tokens=False).input_ids for t in texts]
    Lm = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), Lm), PAD, dtype=torch.long)
    mask = torch.zeros((len(id_lists), Lm), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, Lm - len(x):] = torch.tensor(x)
        mask[i, Lm - len(x):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    o = m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    return dict(cache=o.past_key_values, mask=mask, last=pos[:, -1].clone(), L=Lm, n=[len(x) for x in id_lists])


@torch.no_grad()
def fwd(ids, cache, mask2d, last):
    B, n = ids.shape
    pos = last[:, None] + 1 + torch.arange(n, device=dev)[None]
    mk = torch.cat([mask2d, torch.ones(B, n, dtype=mask2d.dtype, device=dev)], 1)
    o = m(input_ids=ids, past_key_values=cache, position_ids=pos, attention_mask=mk, use_cache=True, logits_to_keep=1)
    return o.logits[:, -1].float(), o.past_key_values, mk, last + n


def query_ids(q, B):
    ids = tok(q + CLOSE, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    return ids.expand(B, -1)


@torch.no_grad()
def run(base, qids, ncont, edit=None, gen=True, capq=0):
    """base = prefill (cache copied); edit(cache) mutates S in place; capq > 0 captures the linear layers' decode queries for the first capq single-token steps."""
    cache = copy.deepcopy(base["cache"])
    if edit is not None:
        edit(cache)
    lg, cache, mask, last = fwd(qids, cache, base["mask"], base["last"])
    first = lg.clone()
    if not gen:
        return first, None
    cur = lg.argmax(-1)
    toks, done = [], torch.zeros_like(cur, dtype=torch.bool)
    for step in range(ncont):
        toks.append(cur)
        for e in EOS:
            done |= cur == e
        if bool(done.all()):
            break
        QCAP["on"] = step < capq
        lg, cache, mask, last = fwd(cur[:, None], cache, mask, last)
        QCAP["on"] = False
        cur = lg.argmax(-1)
    out = torch.stack(toks, 1).cpu().tolist()
    texts = []
    for r in out:
        cut = len(r)
        for k, t in enumerate(r):
            if t in EOS:
                cut = k
                break
        texts.append(tok.decode(r[:cut], skip_special_tokens=True))
    return first, texts


# ------------------------------------------------------------------------------------------------------------ deltas
def hnorm(x):
    return x.flatten(-2).norm(dim=-1)                                     # per (row, head)


def haar(shape_bh, n, g):
    A = torch.randn(*shape_bh, n, n, device=dev, generator=g)
    Q, Rr = torch.linalg.qr(A)
    return Q * torch.sign(torch.diagonal(Rr, dim1=-2, dim2=-1)).unsqueeze(-2)


def gen_for(code, l):
    return torch.Generator(device=dev).manual_seed(SEED * 1000 + code * 100 + l)


ARM_KIND = {"NS": "NS", "neg": "neg", "xitem": "xitem", "rotK": "rotK", "rotV": "rotV", "rotKV": "rotKV", "gauss": "gauss",
            "gK_in": "gK_in", "gK_out": "gK_out", "gV_in": "gV_in", "gV_out": "gV_out"}
for b in ("lo", "mid", "hi"):
    ARM_KIND["band_" + b] = "gauss"
    ARM_KIND["loo_" + b] = "gauss"


def layers_of(name):
    if name.startswith("band_"):
        return BANDS[name[5:]]
    if name.startswith("loo_"):
        return [l for l in LS if l not in BANDS[name[4:]]]
    return LS


def raw_delta(kind, l, ST):
    """unscaled delta for one layer; ST = per-batch state tensors.  Random tensors depend on (draw, question batch, kind family, layer) only."""
    d = ST["d"][l]
    qb = ST["qi"] * 10
    if kind == "NS":
        return d
    if kind == "neg":
        return -d
    if kind == "xitem":
        return torch.roll(d, 1, dims=0)                                   # row i gets the d of row i-1 (a derangement for B >= 2)
    if kind in ("rotK", "rotV", "rotKV"):
        g = gen_for(qb + {"rotK": 2, "rotV": 3, "rotKV": 4}[kind], l)
        B, H = d.shape[:2]
        x = d
        if kind in ("rotK", "rotKV"):
            x = haar((B, H), DK, g) @ x
        if kind in ("rotV", "rotKV"):
            x = x @ haar((B, H), DV, g)
        return x
    G = torch.randn(d.shape, device=dev, generator=gen_for(qb + 1, l))
    if kind == "gauss":
        return G
    if kind.startswith("gK"):
        Uk = ST["Uk"][l]                                                  # [B, H, dk, dk] left singular vectors of S_H, columns >= r zeroed
        PG = Uk @ (Uk.transpose(-1, -2) @ G)
        return PG if kind == "gK_in" else G - PG
    Wk = ST["Wk"][l]                                                      # [B, H, dv, dv] right singular vectors of S_H, columns >= r zeroed
    GP = (G @ Wk) @ Wk.transpose(-1, -2)
    return GP if kind == "gV_in" else G - GP


def delta(name, scale, l, ST):
    x = raw_delta(ARM_KIND[name], l, ST)
    tgt = scale * ST["dn"][l]
    return x * (tgt / hnorm(x).clamp_min(1e-30))[..., None, None]


def edit_add(name, scale, ST):
    lays = set(layers_of(name))

    def f(c):
        for l in LS:
            if l in lays:
                SH = ST["SH"][l]
                L.set_S(c, l, (SH + delta(name, scale, l, ST)).to(L.S_of(c, l).dtype))
    return f


def edit_own(ST):
    def f(c):
        for l in LS:
            L.set_S(c, l, L.S_of(c, l).clone())
    return f


def edit_zero_delta(ST):
    def f(c):
        for l in LS:
            L.set_S(c, l, (ST["SH"][l] + torch.zeros_like(ST["SH"][l])).to(L.S_of(c, l).dtype))
    return f


# ------------------------------------------------------------------------------------------------------------ state tensors, NS1, checks
def r90(s):
    e = s.pow(2)
    c = e.cumsum(-1) / e.sum(-1, keepdim=True).clamp_min(1e-30)
    return (c < 0.9).sum(-1) + 1                                          # smallest rank holding >= 90 % of ||S||_F^2


def gram_eig(x, side):
    """singular values (descending) and singular vectors of x from a float64 eigh of the Gram matrix (batched GPU SVD is ~200x slower at 128 x 128):
    side 'K' -> x x^T [dk, dk] (left singular vectors), 'V' -> x^T x [dv, dv] (right singular vectors).  Only the top min(dk, dv) are returned."""
    x = x.double()
    G = x @ x.transpose(-1, -2) if side == "K" else x.transpose(-1, -2) @ x
    ev, U = torch.linalg.eigh(G)
    k = min(x.shape[-2], x.shape[-1])
    ev, U = ev.flip(-1)[..., :k].clamp_min(0), U.flip(-1)[..., :k]
    return ev.sqrt().float(), U.float()


def svals(x):
    x = x.double()
    G = x @ x.transpose(-1, -2) if x.shape[-2] <= x.shape[-1] else x.transpose(-1, -2) @ x
    return torch.linalg.eigvalsh(G).flip(-1).clamp_min(0).sqrt().float()


def srank(x):
    s = svals(x)
    return s.pow(2).sum(-1) / s[..., 0].pow(2).clamp_min(1e-30)


def states(H, N):
    ST = {"SH": {}, "d": {}, "dn": {}, "Uk": {}, "Wk": {}, "r": {}}
    for l in LS:
        SH = L.S_of(H["cache"], l).float().clone()
        assert tuple(SH.shape[1:]) == (HV, DK, DV), (SH.shape, HV, DK, DV)
        SN = L.S_of(N["cache"], l).float()
        ST["SH"][l] = SH
        ST["d"][l] = SN - SH
        ST["dn"][l] = hnorm(SN - SH)
        s, U = gram_eig(SH, "K")                                            # U [.., dk, k], k = min(dk, dv)
        _, W = gram_eig(SH, "V")                                            # W [.., dv, k]
        r = r90(s)
        mk = (torch.arange(s.shape[-1], device=dev)[None, None] < r[..., None]).float()
        ST["Uk"][l] = U * mk[..., None, :]                                  # P_K = Uk Uk^T (top-r left singular vectors)
        ST["Wk"][l] = W * mk[..., None, :]                                  # P_V = Wk Wk^T (top-r right singular vectors)
        ST["r"][l] = r
    return ST


def ns1(ST, qcap):
    """per (row, layer, head) arrays, lists [layer][row][head]."""
    o = {k: [] for k in ("rho", "sr_d", "sr_SH", "sr_gauss", "r", "eK_d", "eV_d", "chance_K", "chance_V", "rt_d", "rt_gauss", "rt_rotKV", "nSH", "nd")}
    for l in LS:
        SH, d = ST["SH"][l], ST["d"][l]
        G = delta("gauss", 1.0, l, ST)
        nSH = hnorm(SH)
        o["rho"].append((ST["dn"][l] / nSH.clamp_min(1e-30)))
        o["nSH"].append(nSH)
        o["nd"].append(ST["dn"][l])
        o["sr_d"].append(srank(d))
        o["sr_SH"].append(srank(SH))
        o["sr_gauss"].append(srank(G))
        Uk, Wk = ST["Uk"][l], ST["Wk"][l]
        dd = d.flatten(-2).pow(2).sum(-1).clamp_min(1e-30)
        o["eK_d"].append((Uk.transpose(-1, -2) @ d).flatten(-2).pow(2).sum(-1) / dd)
        o["eV_d"].append((d @ Wk).flatten(-2).pow(2).sum(-1) / dd)
        o["r"].append(ST["r"][l].float())
        o["chance_K"].append(ST["r"][l].float() / DK)
        o["chance_V"].append(ST["r"][l].float() / DV)
        if l in qcap and len(qcap[l]):
            q = torch.stack(qcap[l], 0)                                   # [T, B, H, dk]
            q = q / q.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            den = torch.einsum("tbhk,bhkv->tbhv", q, SH).norm(dim=-1).clamp_min(1e-30)
            for nm, Zt in (("rt_d", d), ("rt_gauss", G), ("rt_rotKV", delta("rotKV", 1.0, l, ST))):
                o[nm].append((torch.einsum("tbhk,bhkv->tbhv", q, Zt).norm(dim=-1) / den).mean(0))   # mean over the decode positions
        else:
            for nm in ("rt_d", "rt_gauss", "rt_rotKV"):
                o[nm].append(torch.full_like(nSH, float("nan")))
    return {k: [[[round(float(x), 6) for x in row] for row in v.cpu().tolist()] for v in vs] for k, vs in o.items()}, {l: len(qcap.get(l, [])) for l in LS}


def arm_checks(name, scale, ST):
    """identity checks on the constructed delta (all layers of the arm): per-head norm, rotation singular values, projector energies."""
    ch = dict(norm_rel=0.0)
    for l in layers_of(name):
        x = delta(name, scale, l, ST)
        tgt = scale * ST["dn"][l]
        ok = tgt > 1e-6 * ST["dn"][l].max()
        ch["norm_rel"] = max(ch["norm_rel"], float(((hnorm(x) - tgt).abs() / tgt.clamp_min(1e-30))[ok].max()))
        kind = ARM_KIND[name]
        if kind in ("rotK", "rotV", "rotKV", "neg", "xitem") or kind == "NS":
            if kind in ("rotK", "rotV", "rotKV"):
                s1, s0 = svals(x), scale * svals(ST["d"][l])
                e = ((s1 - s0).abs().max(-1).values / s0[..., 0].clamp_min(1e-30))[ok]
                ch["sv_rel"] = max(ch.get("sv_rel", 0.0), float(e.max()))
        if kind in ("gK_in", "gK_out"):
            Uk = ST["Uk"][l]
            inn = (Uk.transpose(-1, -2) @ x).flatten(-2).pow(2).sum(-1) / x.flatten(-2).pow(2).sum(-1).clamp_min(1e-30)
            v = (1 - inn) if kind == "gK_in" else inn
            ch["wrong_side_energy"] = max(ch.get("wrong_side_energy", 0.0), float(v[ok].max()))
        if kind in ("gV_in", "gV_out"):
            Wk = ST["Wk"][l]
            inn = (x @ Wk).flatten(-2).pow(2).sum(-1) / x.flatten(-2).pow(2).sum(-1).clamp_min(1e-30)
            v = (1 - inn) if kind == "gV_in" else inn
            ch["wrong_side_energy"] = max(ch.get("wrong_side_energy", 0.0), float(v[ok].max()))
    return ch


# ------------------------------------------------------------------------------------------------------------ arms
NS2 = ["NS", "neg", "xitem", "rotK", "rotV", "rotKV", "gauss", "gK_in", "gK_out", "gV_in", "gV_out"]
NS3 = ["band_lo", "band_mid", "band_hi", "loo_lo", "loo_mid", "loo_hi"]


def arm_list():
    arms = [("full", None, None), ("Nrun", None, None)]
    for s, tag in ((1.0, "x1"), (0.3, "x03")):
        arms += [(f"{n}_{tag}", n, s) for n in NS2]
    arms += [(f"{n}_x1", n, 1.0) for n in NS3]
    if a.model.endswith("9B"):
        arms += [(f"{n}_x03", n, 0.3) for n in NS3]
    if a.olmo_scale > 0:
        arms += [(f"gauss_xrho", "gauss", float(a.olmo_scale))]
    return arms


def logsm(x):
    return torch.log_softmax(x.float(), -1)


def do_batch(H, N, qi, q, ncont, ST, capq):
    B = H["mask"].shape[0]
    qids = query_ids(q, B)
    f_full, _ = run(H, qids, 0, gen=False)
    f_own, _ = run(H, qids, 0, edit=edit_own(ST), gen=False)
    f_zd, _ = run(H, qids, 0, edit=edit_zero_delta(ST), gen=False)
    mx = lambda x, y: (x - y).abs().max(-1).values.cpu().tolist()
    chk = dict(own_vs_full=mx(f_own, f_full), zero_delta_vs_full=mx(f_zd, f_full), arms={})
    lp_full = logsm(f_full)
    texts, first = {}, {}
    for arm, kind, scale in arm_list():
        if arm == "Nrun":
            f, tx = run(N, qids, ncont)
        elif arm == "full":
            QCAP["buf"] = {}
            f, tx = run(H, qids, ncont, capq=capq)
        else:
            if qi == 0:                                                   # identity checks of the constructions on the first question batch of each job
                chk["arms"][arm] = arm_checks(kind, scale, ST)
            f, tx = run(H, qids, ncont, edit=edit_add(kind, scale, ST))
        lp = logsm(f)
        kl = (lp_full.exp() * (lp_full - lp)).sum(-1)
        eos = lp.exp()[:, EOSL].sum(-1)
        texts[arm] = tx
        first[arm] = dict(kl=[round(float(x), 6) for x in kl.cpu()], eos=[round(float(x), 6) for x in eos.cpu()], top1=f.argmax(-1).cpu().tolist())
    return texts, first, chk


def task_lang(ncont, nitems, qs):
    items = D.lang_items(SPLIT, nitems)
    keep = None
    if a.keep:
        keep = json.load(open(a.keep))["lang"]["keep"]
    res = dict(items=[dict(item=x["item"], host=x["host"], donor=x["donor"]) for x in items], q=qs, keep=keep, batches=[], first=[], checks=[])
    H = prefill([x["tH"] for x in items])
    N = prefill([x["tN"] for x in items])
    ST = states(H, N)
    for qi, q in enumerate(qs):
        ST["qi"] = qi
        tx, fs, chk = do_batch(H, N, qi, q, ncont, ST, capq=8 if qi == 0 else 0)
        if qi == 0:
            res["ns1"], res["ns1_qcount"] = ns1(ST, QCAP["buf"])
            res["ns1_r_note"] = "states at the end of the context are the same for every question; NS1 is computed once per item (question 0 decode queries for read-through)"
        res["batches"].append(tx)
        res["first"].append(fs)
        res["checks"].append(chk)
        torch.cuda.empty_cache()
        print("lang q", qi, "sec", round(time.time() - t0), "own", round(max(chk["own_vs_full"]), 5), "zd", round(max(chk["zero_delta_vs_full"]), 5), flush=True)
        R["tasks"]["lang"] = res
        save()
    return res


R["orientation"] = orientation()
print("orientation", R["orientation"], flush=True)
if a.mode == "par":
    task_lang(8, 4, D.LANG_Q["d1"][:1])
else:
    task_lang(48, a.nlang, D.LANG_Q[a.mode])
# identity summary
ch = R["tasks"]["lang"]["checks"]
own = max(max(c["own_vs_full"] + c["zero_delta_vs_full"]) for c in ch)
nr = max([v["norm_rel"] for c in ch for v in c["arms"].values()])
sv = max([v.get("sv_rel", 0.0) for c in ch for v in c["arms"].values()])
we = max([v.get("wrong_side_energy", 0.0) for c in ch for v in c["arms"].values()])
o = R["orientation"]
R["identity"] = dict(own=own, norm_rel=nr, sv_rel=sv, wrong_side_energy=we, orient=o["err_query_on_dk"],
                     ok=bool(own < 2e-2 and nr < 1e-3 and sv < 1e-3 and we < 1e-3 and o["err_query_on_dk"] < 1e-3 and (o["err_query_on_dv"] is None or o["err_query_on_dv"] > 0.1) and o["state_unchanged"] < 1e-4))
R["sec"] = round(time.time() - t0)
save()
print("identity", R["identity"], flush=True)
print("done sec", R["sec"], flush=True)
