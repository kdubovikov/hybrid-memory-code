"""ZJ5 part iv (cluster): single-layer state-edit formula on other kernels: pure Gated DeltaNet 1.3B (g13, fla native layers) and Olmo-Hybrid-7B (HF olmo_hybrid + fla kernels).  Registration: [record ZJ5, not released].
Per Wikipedia passage (ZJ4's loader and hooks, `hybridmem.state_perturbation.hooks`): pass 1 records the state of every linear layer after p tokens for host text A and donor text B.  Pass 2 is ONE batch of rows that all carry text A:
row 0 = host, row 1 + l_i = swap (S := S_B) at linear layer l_i alone, row 1 + NL + l_i = norm-matched random edit at l_i alone; the writes happen at position p; the kernel outputs of all layers are captured.
The closed form  d o_t = dS^T qt(t -> p-1)  (hybridmem.delta_rule_algebra.adjoint_tail on the host row's captured q, k, g, beta) is compared, for every edited layer and t in p .. T-1, with (a) the kernel output difference
edited row - host row and (b) an exact fp32 replay.  usage: experiments/identities/edit_identity/run_other_architectures.py --model M --tag g13|olmo --draw d1|d2 --out DIR"""
import argparse, json, random, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--tag", required=True)
ap.add_argument("--draw", required=True, choices=["dev", "d1", "d2"])
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=12)
ap.add_argument("--p", type=int, default=256)
ap.add_argument("--Tc", type=int, default=64)
ap.add_argument("--data", default="data/wikipedia/passive_decay_documents.json")
a = ap.parse_args()
import torch  # noqa: E402
torch.set_grad_enabled(False)
from hybridmem import state_perturbation as Z4  # noqa: E402
from hybridmem import delta_rule_algebra as L  # noqa: E402
from hybridmem import arch  # noqa: E402

SEED0 = {"dev": 37550, "d1": 37551, "d2": 37552}[a.draw]
T = a.p + a.Tc
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
t00 = time.time()
log = lambda s: print(f"[zj5 arch {a.tag}/{a.draw} {time.time() - t00:.0f}s] {s}", flush=True)  # noqa: E731
torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
tok, hf = arch.load(a.model, torch.float32)
hf = hf.to("cuda").eval()
try:
    desc = arch.describe(hf, tok)
except AttributeError:         # Olmo-Hybrid: as in ZJ4 (arch.describe expects out_proj; the lab is not edited)
    from types import SimpleNamespace
    lays = hf.model.layers
    desc = SimpleNamespace(family="hf_linear", base=hf.model, L=len(lays),
                           kind=["delta" if hasattr(l, "linear_attn") else "softmax" for l in lays],
                           mixer=[l.linear_attn if hasattr(l, "linear_attn") else l.self_attn for l in lays])
fla_conv = False
if desc.family == "hf_linear":
    lmod = sys.modules[type(next(l for l in hf.model.layers if hasattr(l, "linear_attn")).linear_attn).__module__]
    import functools

    def _unwrap(f):
        while getattr(f, "__wrapped__", None) is not None:
            f = f.__wrapped__
        return f
    from fla.modules.causal_conv1d import causal_conv1d as fc

    def conv_fn(hidden_states, weight, bias=None, activation=None, **kw):
        y, _ = fc(hidden_states.transpose(1, 2).contiguous(), weight, bias, activation=activation)
        return y.transpose(1, 2).contiguous()
    lmod.causal_conv1d_fn = conv_fn
M = Z4.Model(hf, desc, "cuda")
log(f"model {a.model} family {M.family} layers {desc.L} linear {len(M.Ls)} softmax {M.soft}")
WIKI = json.load(open(a.data))
pool = list(range(len(WIKI)))
random.Random(37550).shuffle(pool)
off = {"dev": 0, "d1": 16, "d2": 64}[a.draw]
PAIRS = [(pool[off + i], pool[off + 32 + i]) for i in range(a.n)]
bos = tok.bos_token_id if tok.bos_token_id is not None else tok.convert_tokens_to_ids("<|endoftext|>")


def ids_of(art):
    enc = tok(art["text"], add_special_tokens=False)["input_ids"]
    assert len(enc) >= T - 1, len(enc)
    return torch.tensor([bos] + enc[:T - 1])


Ls = M.Ls
NLy = len(Ls)
gen = torch.Generator(device="cuda").manual_seed(SEED0)
store = {k: [] for k in ("e_alg", "e_ker", "e_kabs", "rel_edit", "par", "e_kabs_t")}
meta = dict(model=a.model, tag=a.tag, draw=a.draw, p=a.p, Tc=a.Tc, Ls=Ls, pairs=PAIRS, seed0=SEED0, kinds=M.kind, checks=[])
NV = 2          # swap, rand


def save():
    np.savez_compressed(out / f"arch_{a.tag}_{a.draw}.npz", **{k: np.stack(v) for k, v in store.items() if v})
    json.dump(meta, open(out / f"arch_{a.tag}_{a.draw}.meta.json", "w"))


for n_, (ia, ib) in enumerate(PAIRS):
    t0 = time.time()
    ida, idb = ids_of(WIKI[ia]), ids_of(WIKI[ib])
    p = a.p
    # pass 1: states of host A and donor B after p tokens
    Sp1, w1 = {}, {}
    for l in Ls:
        def rec(S, l=l):
            Sp1[l] = S.detach().clone()
            return S
        w1[l] = [(p, rec)]
    with Z4.hooks(M, set(), w1):
        M.base(input_ids=torch.stack([ida, idb]).cuda(), use_cache=False)
    dS, Rm = {}, {}
    for l in Ls:
        D = (Sp1[l][1] - Sp1[l][0]).float()
        dS[l] = D
        Zr = torch.randn(D.shape, generator=gen, device="cuda")
        Rm[l] = Zr / Zr.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-30) * D.norm(dim=(-1, -2), keepdim=True)
    # pass 2: row 0 host, rows 1.. one edited row per (variant, layer)
    nrow = 1 + NV * NLy
    ids2 = ida[None].repeat(nrow, 1).cuda()
    w2 = {}
    for li, l in enumerate(Ls):
        rs, rr = 1 + li, 1 + NLy + li

        def fn(S, l=l, rs=rs, rr=rr):
            S2 = S.clone()
            S2[rs] = S[rs] + dS[l]
            S2[rr] = S[rr] + Rm[l]
            return S2
        w2[l] = [(p, fn)]
    with Z4.hooks(M, set(Ls), w2) as got:
        M.base(input_ids=ids2, use_cache=False)
    arrs = {k: np.full((NV, NLy), np.nan, np.float32) for k in ("e_alg", "e_ker", "e_kabs", "rel_edit")}
    par = np.full(NLy, np.nan, np.float32)
    ekt = np.full((NV, NLy, T - p), np.nan, np.float32)
    for li, l in enumerate(Ls):
        cn = Z4.prep_layer(M.kind[l], got[l])              # q,k,v,g,b [R,H,T,*], o [R,H,T,dv]
        q = cn["q"][0, :, p:].transpose(0, 1).contiguous()  # [n,H,dk]
        k = cn["k"][0, :, p:].transpose(0, 1).contiguous()
        v = cn["v"][0, :, p:].transpose(0, 1).contiguous()
        al = cn["g"][0, :, p:].transpose(0, 1).exp().contiguous()
        be = cn["b"][0, :, p:].transpose(0, 1).contiguous()
        o = cn["o"][:, :, p:].transpose(1, 2).float()      # [R,n,H,dv]
        S0 = Sp1[l][0].float()[None]
        Qt = L.adjoint_tail(q, k, al, be)
        rows = [1 + li, 1 + NLy + li]
        dsl = torch.stack([dS[l], Rm[l]])
        d_pred = torch.einsum("rhkv,thk->rthv", dsl, Qt)
        rep0 = L.replay(q, k, v, al, be, S0)[0]
        rep_e = L.replay(q, k, v, al, be, S0 + dsl)
        d_rep = rep_e - rep0[None]
        d_act = o[rows] - o[0][None]
        par[li] = ((rep0 - o[0]).norm() / o[0].norm().clamp_min(1e-30)).item()
        for vi in range(NV):
            arrs["e_alg"][vi, li] = ((d_rep[vi] - d_pred[vi]).norm() / d_rep[vi].norm().clamp_min(1e-30)).item()
            arrs["e_ker"][vi, li] = ((d_act[vi] - d_pred[vi]).norm() / d_act[vi].norm().clamp_min(1e-30)).item()
            arrs["e_kabs"][vi, li] = ((d_act[vi] - d_pred[vi]).norm() / o[0].norm().clamp_min(1e-30)).item()
            arrs["rel_edit"][vi, li] = (d_act[vi].norm() / o[0].norm().clamp_min(1e-30)).item()
            ekt[vi, li] = ((d_act[vi] - d_pred[vi]).flatten(1).norm(dim=1) / o[0].flatten(1).norm(dim=1).clamp_min(1e-30)).cpu().numpy()
    for k_, v_ in arrs.items():
        store[k_].append(v_)
    store["par"].append(par); store["e_kabs_t"].append(ekt)
    meta["checks"].append(dict(par_max=float(np.nanmax(par)), e_alg_max=float(np.nanmax(arrs["e_alg"])), e_ker_med=float(np.nanmedian(arrs["e_ker"]))))
    del got
    torch.cuda.empty_cache()
    log(f"passage {n_} ({ia},{ib}) {time.time() - t0:.1f}s par_max {np.nanmax(par):.2e} e_alg_max {np.nanmax(arrs['e_alg']):.2e} e_ker_med {np.nanmedian(arrs['e_ker']):.2e}")
    if (n_ + 1) % 4 == 0:
        save()
save()
log("done")
