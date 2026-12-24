"""ZK3 (wave 38): read-gain law with provably unread (null-space) controls.  Library: exact algebra of write placement, loaders, topic classes and readouts.
Registration: [record ZK3, not released].

Kernel orientation (as hybridmem.delta_rule_algebra): state S [dk, dv] per head, S_t = A_t S_{t-1} + beta_t k_t v_t^T, A_t = alpha_t (I - beta_t k_t k_t^T), read o_t = S_t^T q_t.
A write dS placed before token p changes the SAME layer's read at every t >= p by exactly dS^T qt(t -> p-1), qt = A_p ... A_t q_t (adjoint query; ZJ5, validated to
fp32 round-off).  Given a fixed token sequence, a write whose key side is orthogonal to every qt(t) over the scored horizon changes the layer's output at no scored
position; applied to every linear layer at once it therefore changes nothing at any scored position (induction over layers: the inputs of each layer are unchanged).

`build_layer` builds, for one layer, all arms of Part A (teacher-forced) as edit tensors E [R, H, dk, dv] from the donor-minus-host state difference dS and the host run's
adjoint queries; `gains` computes the first-order read of any edit.  Pure torch; CPU-testable (`selftest`)."""
from __future__ import annotations
import functools
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
from hybridmem import delta_rule_algebra as J5  # noqa: E402

TAU2 = 1e-6            # relative eigenvalue threshold of the Gram matrix of the adjoint queries (tau = 1e-3): directions below it count as unread
RK = 8                 # rank of the constructive (rank-r) placements
NW1 = 16               # window 1 = readout positions j in [0, 16); window 2 = [16, n)
DOSES = [0.125, 0.25, 0.5, 1.0, 2.0, 4.0]
DOSES_B = [1.0, 4.0]
KSN = [4.0, 16.0]       # rawsn_k = P_S X + k P_N X (same read as the natural write, null part inflated k-fold)
CAP = 100.0
WIN = ("W1", "W2", "ALL")


def dname(d):
    return f"{d:g}"


def arm_names():
    """row order of every pass-2 batch (Part A)"""
    n = ["host", "zero", "swapS"]
    n += [f"raw_{dname(d)}" for d in DOSES]
    n += [f"rawspan_{dname(d)}" for d in DOSES]
    n += [f"rawnull_{dname(d)}" for d in DOSES_B]
    n += [f"rawsn_{dname(k)}" for k in KSN]
    n += [f"spanrm_{dname(d)}" for d in DOSES]
    for k in ("rawr", "span", "null"):
        n += [f"{k}_{dname(d)}" for d in DOSES_B]
    n += [f"randF_{dname(d)}" for d in DOSES_B]
    n += [f"randrm_{dname(d)}" for d in DOSES_B]
    n += [f"rawnullS_{dname(d)}" for d in DOSES_B]
    return n


# ------------------------------------------------------------------------------------------------------------------ algebra
def gram_eig(Q):
    """Q [H,n,dk] (float64) -> eigenvalues lam [H,dk] ascending (>= 0), eigenvectors E [H,dk,dk] (columns) of sum_t q_t q_t^T"""
    G = Q.transpose(1, 2) @ Q
    lam, E = torch.linalg.eigh(G)
    return lam.clamp_min(0.0), E


def span_mask(lam):
    """[H,dk] bool: directions that carry the adjoint queries (lam > tau^2 lam_max); everything else is the numerical null space"""
    return lam > (TAU2 * lam[:, -1:]).clamp_min(1e-300)


def proj(X, E, mask):
    """projector onto the masked eigenspace applied to X [H,dk,c]"""
    return E @ (mask[..., None].to(X.dtype) * (E.transpose(1, 2) @ X))


def g2_of(X, Q, w1=None, rraw=None):
    """first-order read: mean over positions of ||X^T q_j||^2 for X [H,dk,dv], Q [n,H,dk] -> [H, 3] (window 1, window 2, all); with `rraw` [n,H,dv] (the read vectors of the natural write)
    also the mean inner product <X^T q_j, rraw_j> -> ([H,3], [H,3])"""
    w1 = NW1 if w1 is None else w1
    r = torch.einsum("hkv,thk->thv", X.double(), Q.double())
    e = (r ** 2).sum(-1)                                      # [n,H]
    g = torch.stack([e[:w1].mean(0), e[w1:].mean(0), e.mean(0)], -1)
    if rraw is None:
        return g
    c = (r * rraw).sum(-1)
    return g, torch.stack([c[:w1].mean(0), c[w1:].mean(0), c.mean(0)], -1)


def build_layer(dS, Qt, names, gen, w1=None):
    """dS [H,dk,dv] fp32 (donor minus host state at p); Qt [n,H,dk] fp32 adjoint queries of the host run (row j = readout position p + j).
    Returns E [R,H,dk,dv] fp32 (rows in `names`; host / zero are 0, swapS is filled by the caller) and info (numpy): g2 [R,H,3], fro2 [R,H], null_frac [H], rank [H], cap [R,H] share capped."""
    w1 = NW1 if w1 is None else w1
    H, dk, dv = dS.shape
    n = Qt.shape[0]
    dev = dS.device
    Q64 = Qt.double().permute(1, 0, 2).contiguous()           # [H,n,dk]
    lam, E = gram_eig(Q64)
    mask = span_mask(lam)
    nullity = dk - int(mask.sum(-1).max())
    assert nullity >= RK, f"null space too small for a rank-{RK} placement: dk {dk}, max rank {int(mask.sum(-1).max())} (horizon n = {n})"
    lam1, E1 = gram_eig(Q64[:, :w1])
    mask1 = span_mask(lam1)
    d64 = dS.double()
    PS = proj(d64, E, mask)
    PN = d64 - PS
    PS1 = proj(d64, E1, mask1)
    PN1 = d64 - PS1
    U, S, Vh = torch.linalg.svd(d64, full_matrices=False)
    Ur, Sr, Vr = U[..., :RK], S[..., :RK], Vh[..., :RK, :]
    rawr = (Ur * Sr[:, None, :]) @ Vr
    top = E[..., -RK:].flip(-1)                               # eigenvectors of the largest eigenvalues, descending
    sg = torch.sign((top * Ur).sum(-2, keepdim=True))
    sg = torch.where(sg == 0, torch.ones_like(sg), sg)
    spanr = ((top * sg) * Sr[:, None, :]) @ Vr
    gg = torch.randn(H, dk, RK, generator=gen, device=dev, dtype=torch.float64)
    X = Ur + 1e-3 * gg * Ur.norm(dim=-2, keepdim=True)
    XN = X - proj(X, E, mask)
    Qn, _ = torch.linalg.qr(XN)
    sg2 = torch.sign((Qn * XN).sum(-2, keepdim=True))
    sg2 = torch.where(sg2 == 0, torch.ones_like(sg2), sg2)
    nullr = ((Qn * sg2) * Sr[:, None, :]) @ Vr
    Rg = torch.randn(H, dk, dv, generator=gen, device=dev, dtype=torch.float64)
    fro = d64.flatten(1).norm(dim=-1)[:, None, None]
    Rg = Rg / Rg.flatten(1).norm(dim=-1).clamp_min(1e-300)[:, None, None] * fro
    g_raw = g2_of(dS, Qt, w1)[:, 0].double()                  # window-1 read of the unit raw write
    g_span = g2_of(spanr, Qt, w1)[:, 0].double()
    g_rg = g2_of(Rg, Qt, w1)[:, 0].double()
    capf = {}

    def scaled(base, g_base, d, key):
        c = d * torch.sqrt(g_raw / g_base.clamp_min(1e-300))
        capped = c > CAP
        capf[key] = capped.float()
        return (c.clamp(max=CAP))[:, None, None] * base

    R = len(names)
    out = torch.zeros(R, H, dk, dv, dtype=torch.float64, device=dev)
    cap = np.zeros((R, H), np.float32)
    for i, nm in enumerate(names):
        if nm in ("host", "zero", "swapS"):
            continue
        kind, d = nm.rsplit("_", 1)
        d = float(d)
        if kind == "raw":
            out[i] = d * d64
        elif kind == "rawspan":
            out[i] = d * PS
        elif kind == "rawnull":
            out[i] = d * PN
        elif kind == "rawsn":                                     # d is the null multiplier k here
            out[i] = PS + d * PN
        elif kind == "rawnullS":
            out[i] = d * PN1
        elif kind == "rawr":
            out[i] = d * rawr
        elif kind == "span":
            out[i] = d * spanr
        elif kind == "null":
            out[i] = d * nullr
        elif kind == "randF":
            out[i] = d * Rg
        elif kind == "spanrm":
            out[i] = scaled(spanr, g_span, d, nm)
            cap[i] = capf[nm].cpu().numpy()
        elif kind == "randrm":
            out[i] = scaled(Rg, g_rg, d, nm)
            cap[i] = capf[nm].cpu().numpy()
        else:
            raise KeyError(nm)
    Ef = out.float()
    g2 = np.zeros((R, H, 3), np.float32)
    x2 = np.zeros((R, H, 3), np.float32)
    fro2 = np.zeros((R, H), np.float32)
    rraw = torch.einsum("hkv,thk->thv", dS.double(), Qt.double())
    for i in range(R):
        if names[i] in ("host", "zero"):
            continue
        X_ = dS if names[i] == "swapS" else Ef[i]
        g_, x_ = g2_of(X_, Qt, w1, rraw)
        g2[i], x2[i] = g_.cpu().numpy(), x_.cpu().numpy()
        fro2[i] = (X_.double() ** 2).sum((-1, -2)).cpu().numpy()
    u2 = (Ur ** 2).sum(-2)                                   # [H,RK] = 1
    nf = ((XN ** 2).sum(-2) / (X ** 2).sum(-2)).mean(-1)     # mean share of the (jittered) raw key side that lies in the null space
    info = dict(g2=g2, x2=x2, fro2=fro2, null_frac=nf.cpu().numpy().astype(np.float32), rank=mask.sum(-1).cpu().numpy().astype(np.int32),
                rank1=mask1.sum(-1).cpu().numpy().astype(np.int32), cap=cap)
    return Ef, info


# ------------------------------------------------------------------------------------------------------------------ adjoint queries of a captured layer
def adjoint_of(cn, kind, p, n):
    """cn: Z4.prep_layer output of the 2-row pass 1 (row 0 = host); returns Qt [n,H,dk] (row j: adjoint query of readout position p + j for an edit before token p)"""
    q = cn["q"][0, :, p:p + n].transpose(0, 1).contiguous()
    k = cn["k"][0, :, p:p + n].transpose(0, 1).contiguous()
    al = cn["g"][0, :, p:p + n].transpose(0, 1).exp().contiguous()
    be = torch.zeros_like(al) if cn["b"] is None else cn["b"][0, :, p:p + n].transpose(0, 1).contiguous()
    return J5.adjoint_tail(q, k, al, be)


# ------------------------------------------------------------------------------------------------------------------ topic classes
def corpus_counts(tok, wiki, ntok=800):
    """token-id counts over the first `ntok` tokens of every article of the file (tokenizer of the model)"""
    cnt = {}
    for a in wiki:
        for t in tok(a["text"], add_special_tokens=False)["input_ids"][:ntok]:
            cnt[t] = cnt.get(t, 0) + 1
    return cnt


def class_sets(cnt, ids_a, ids_b, p, rng, nfreq=1500, special=()):
    """D = content tokens of the donor's prefix (ids_b[1:p]) that do not occur in the host's text and are not among the `nfreq` most frequent corpus tokens;
    R = a random class of the same size drawn (seeded, never by any outcome) from corpus tokens (count >= 2) outside D, the host's text, the donor's prefix and the frequent set."""
    freq = set(sorted(cnt, key=lambda t: -cnt[t])[:nfreq])
    a_set = set(ids_a.tolist())
    b_set = set(ids_b[1:p].tolist())
    sp = set(special)
    D = sorted(b_set - a_set - freq - sp)
    pool = sorted(t for t, c in cnt.items() if c >= 2 and t not in freq and t not in a_set and t not in b_set and t not in sp)
    if len(D) == 0 or len(pool) < len(D):
        return D, []
    R = sorted(rng.choice(pool, size=len(D), replace=False).tolist())
    return D, R


@torch.no_grad()
def readouts(M, hs, ids, p, D, R, chunk=8):
    """hs [rows,T,d] final-norm hidden states of the pass-2 rows (all carry the host text `ids` [T]); positions p .. T-2 predict tokens p+1 .. T-1.
    Returns muD, muR, nll, kl [rows, n]: log of the next-token probability mass of the class D / R, NLL of the host text, KL(host row || row)."""
    Rn, T, _ = hs.shape
    n = T - 1 - p
    dev = hs.device
    Di = torch.tensor(D, device=dev, dtype=torch.long)
    Ri = torch.tensor(R, device=dev, dtype=torch.long)
    muD, muR, nll, kl = (torch.zeros(Rn, n, device=dev) for _ in range(4))
    W = M.lm_w.float()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        lg = F.linear(hs[:, p + s:p + e].float(), W)
        lp = torch.log_softmax(lg, -1)
        muD[:, s:e] = torch.logsumexp(lp[..., Di], -1)
        muR[:, s:e] = torch.logsumexp(lp[..., Ri], -1)
        tgt = ids[p + s + 1:p + e + 1].to(dev)
        nll[:, s:e] = -lp.gather(-1, tgt[None, :, None].expand(Rn, -1, 1))[..., 0]
        pr = lp[0].exp()
        kl[:, s:e] = (pr[None] * (lp[0][None] - lp)).sum(-1)
        del lg, lp
    return muD, muR, nll, kl


# ------------------------------------------------------------------------------------------------------------------ model loading (as experiments.identities.passive_decay.run; the lab is read-only)
def load_model(model_id):
    """-> (tok, hf, desc, M (hybridmem.state_perturbation.Model), info).  Qwen3.5: fla conv + fla chunk rule through the HF dispatcher (hybridmem.state_swap.install('fla'));
    Olmo-Hybrid: the same installer pattern on its own module; fla-native GDN and HF Mamba2 as arch.load sets them."""
    from hybridmem import state_perturbation as Z4
    from hybridmem import arch
    tok, hf = arch.load(model_id, torch.float32)
    hf = hf.to("cuda" if torch.cuda.is_available() else "cpu").eval()
    try:
        desc = arch.describe(hf, tok)
    except AttributeError:
        from types import SimpleNamespace
        lays = hf.model.layers
        desc = SimpleNamespace(family="hf_linear", base=hf.model, L=len(lays),
                               kind=["delta" if hasattr(l, "linear_attn") else "softmax" for l in lays],
                               mixer=[l.linear_attn if hasattr(l, "linear_attn") else l.self_attn for l in lays])
    info = dict(fla_conv=False, calls=None, install=None)
    if desc.family == "hf_linear" and torch.cuda.is_available():
        lmod = sys.modules[type(next(l for l in hf.model.layers if hasattr(l, "linear_attn")).linear_attn).__module__]
        if lmod.__name__.endswith("qwen3_5.modeling_qwen3_5"):
            from hybridmem import state_swap as Z3
            install, CALLS = Z3.install, Z3.CALLS
        else:                      # Olmo-Hybrid: the same installer pattern as hybridmem.state_swap.install, on the model's own module (as experiments.identities.passive_decay.run)
            CALLS = {"conv_fn": 0, "chunk": 0}

            def _unwrap(f):
                while getattr(f, "__wrapped__", None) is not None:
                    f = f.__wrapped__
                return f
            REF = dict(fn=lmod.causal_conv1d_fn, chunk=lmod.torch_chunk_gated_delta_rule)
            TORCH = dict(fn=_unwrap(REF["fn"]), chunk=_unwrap(REF["chunk"]))

            def install(mode):
                if mode == "torch":
                    lmod.causal_conv1d_fn, lmod.torch_chunk_gated_delta_rule = TORCH["fn"], TORCH["chunk"]
                    return
                from fla.modules.causal_conv1d import causal_conv1d as fc

                def conv_fn(hidden_states, weight, bias=None, activation=None, **kw):
                    CALLS["conv_fn"] += 1
                    y, _ = fc(hidden_states.transpose(1, 2).contiguous(), weight, bias, activation=activation)
                    return y.transpose(1, 2).contiguous()

                def counted(f):
                    @functools.wraps(f)
                    def g(*a, **k):
                        CALLS["chunk"] += 1
                        return f(*a, **k)
                    return g
                lmod.causal_conv1d_fn = conv_fn
                lmod.torch_chunk_gated_delta_rule = counted(REF["chunk"])
        install("fla")
        info.update(fla_conv=True, calls=CALLS, install=install)
    M = Z4.Model(hf, desc, "cuda" if torch.cuda.is_available() else "cpu")
    return tok, hf, desc, M, info



def parity(M, hf, info, ids):
    """fla conv + fla chunk rule vs the HF torch reference on `ids` [1,T] (hybrids only): conv-call counter > 0 and argmax agreement >= 0.99 (as experiments.identities.passive_decay.run)"""
    if info["install"] is None:
        return None
    res = {}
    for mode in ("torch", "fla"):
        info["install"](mode)
        for k in info["calls"]:
            info["calls"][k] = 0
        h = hf.model(input_ids=ids.to(M.device), use_cache=False).last_hidden_state
        res[mode] = (h, dict(info["calls"]))
    info["install"]("fla")
    ref, fl = res["torch"][0], res["fla"][0]
    lg = lambda h: F.linear(h[0, 32:].float(), M.lm_w.float())  # noqa: E731
    out = dict(hidden_rel=((fl - ref).norm() / ref.norm()).item(), argmax_agree=(lg(fl).argmax(-1) == lg(ref).argmax(-1)).float().mean().item(), calls_fla=res["fla"][1], calls_torch=res["torch"][1])
    assert out["calls_fla"]["conv_fn"] > 0 and out["argmax_agree"] >= 0.99, out
    return out


# ------------------------------------------------------------------------------------------------------------------ one pair (Part A)
@torch.no_grad()
def run_pair(M, ida, idb, p, Tc, D, Rc, gen, names=None):
    """pass 1 (rows host A, donor B) -> adjoint queries and arms; pass 2 (all rows carry A) -> readouts.  ida, idb LongTensor [T].  Returns dict of numpy arrays + checks."""
    from hybridmem import state_perturbation as Z4
    names = names or arm_names()
    ix = {k: i for i, k in enumerate(names)}
    R, Ls = len(names), M.Ls
    dev = M.device
    n = Tc - 1
    Sp1, w1 = {}, {}
    for l in Ls:
        def rec(S, l=l):
            Sp1[l] = S.detach().clone()
            return S
        w1[l] = [(p, rec)]
    with Z4.hooks(M, set(Ls), w1) as got1:
        hs1 = M.base(input_ids=torch.stack([ida, idb]).to(dev), use_cache=False).last_hidden_state
    E, inf = {}, {k: [] for k in ("g2", "x2", "fro2", "null_frac", "rank", "rank1", "cap")}
    for l in Ls:
        cn = Z4.prep_layer(M.kind[l], got1[l])
        Qt = adjoint_of(cn, M.kind[l], p, n)
        dS = (Sp1[l][1] - Sp1[l][0]).float()
        E[l], i_ = build_layer(dS, Qt, names, gen)
        for k in inf:
            inf[k].append(i_[k])
        del cn, Qt
    del got1
    ids2 = ida[None].repeat(R, 1).to(dev)
    w2 = {}
    for l in Ls:
        def fn(S, l=l):
            S2 = S + E[l]
            S2[ix["swapS"]] = Sp1[l][1].float()
            return S2
        w2[l] = [(p, fn)]
    with Z4.hooks(M, set(), w2):
        hs2 = M.base(input_ids=ids2, use_cache=False).last_hidden_state
    sc = hs2[ix["host"]].abs().max().item()
    chk = dict(prefix=max((hs2[r, :p] - hs2[ix["host"], :p]).abs().max().item() for r in range(R)) / sc,
               zero_vs_host=(hs2[ix["zero"]] - hs2[ix["host"]]).abs().max().item() / sc,
               swapS_vs_raw1=(hs2[ix["swapS"], p:] - hs2[ix["raw_1"], p:]).abs().max().item() / sc,
               pass1_vs_pass2_host=(hs1[0] - hs2[ix["host"]]).abs().max().item() / sc)
    chk["ok"] = bool(chk["prefix"] < 1e-4 and chk["zero_vs_host"] < 1e-5 and chk["swapS_vs_raw1"] < 1e-3 and chk["pass1_vs_pass2_host"] < 1e-2)
    muD, muR, nll, kl = readouts(M, hs2, ida, p, D, Rc)
    res = dict(muD=muD.cpu().numpy(), muR=muR.cpu().numpy(), nll=nll.cpu().numpy(), kl=kl.cpu().numpy(),
               g2=np.stack(inf["g2"], 1), x2=np.stack(inf["x2"], 1), fro2=np.stack(inf["fro2"], 1), null_frac=np.stack(inf["null_frac"], 0),
               rank=np.stack(inf["rank"], 0), rank1=np.stack(inf["rank1"], 0), cap=np.stack(inf["cap"], 1))
    del hs1, hs2, E
    return res, chk

# ------------------------------------------------------------------------------------------------------------------ self test
def selftest(dev="cpu"):
    """random layer: (1) the null placements have read 0 on the horizon (to 1e-10 of the span placement), (2) PS + PN = raw, (3) span read >> raw read, (4) spanrm matches raw read per head,
    (5) randrm matches raw read, (6) Frobenius norms of rawr / span / null agree, (7) arm bookkeeping."""
    torch.manual_seed(0)
    H, dk, dv, n = 3, 40, 24, 20
    names = arm_names()
    Qt = torch.randn(n, H, dk) * torch.rand(n, H, 1) + 0.3 * torch.randn(1, H, dk)
    dS = torch.randn(H, dk, dv) * torch.rand(H, 1, 1)
    gen = torch.Generator(device=dev).manual_seed(1)
    E, info = build_layer(dS.to(dev), Qt.to(dev), names, gen, w1=8)
    ix = {k: i for i, k in enumerate(names)}
    g2 = info["g2"]
    err = {}
    err["null_read_vs_span"] = float(g2[ix["null_1"]][:, 2].max() / g2[ix["span_1"]][:, 2].min())
    err["rawnull_read_vs_raw"] = float(g2[ix["rawnull_1"]][:, 2].max() / g2[ix["raw_1"]][:, 2].min())
    err["ps_pn_sum"] = float((E[ix["rawspan_1"]] + E[ix["rawnull_1"]] - E[ix["raw_1"]]).abs().max())
    err["rawspan_read_vs_raw"] = float(np.abs(g2[ix["rawspan_1"]] - g2[ix["raw_1"]]).max() / g2[ix["raw_1"]].max())
    err["span_over_rawr_read"] = float(g2[ix["span_1"]][:, 0].min() / g2[ix["rawr_1"]][:, 0].max())
    err["spanrm_vs_raw_W1"] = float(np.abs(g2[ix["spanrm_1"]][:, 0] / g2[ix["raw_1"]][:, 0] - 1).max())
    err["randrm_vs_raw_W1"] = float(np.abs(g2[ix["randrm_1"]][:, 0] / g2[ix["raw_1"]][:, 0] - 1).max())
    fr = info["fro2"]
    err["fro_rawr_vs_span"] = float(np.abs(fr[ix["span_1"]] / fr[ix["rawr_1"]] - 1).max())
    err["fro_rawr_vs_null"] = float(np.abs(fr[ix["null_1"]] / fr[ix["rawr_1"]] - 1).max())
    err["rawsn_read_vs_raw"] = float(np.abs(g2[ix["rawsn_16"]] - g2[ix["raw_1"]]).max() / g2[ix["raw_1"]].max())
    err["rawsn_fro_ratio"] = float((fr[ix["rawsn_16"]] / fr[ix["raw_1"]]).min())
    err["x2_raw_self"] = float(np.abs(info["x2"][ix["raw_1"]] - g2[ix["raw_1"]]).max() / g2[ix["raw_1"]].max())
    err["fro_randF_vs_raw"] = float(np.abs(fr[ix["randF_1"]] / fr[ix["raw_1"]] - 1).max())
    err["dose_scaling"] = float(np.abs(fr[ix["raw_4"]] / fr[ix["raw_1"]] - 16).max())
    assert err["null_read_vs_span"] < 1e-10 and err["rawnull_read_vs_raw"] < 1e-10 and err["ps_pn_sum"] < 1e-5
    assert err["rawspan_read_vs_raw"] < 1e-8 and err["span_over_rawr_read"] > 1.0
    assert err["spanrm_vs_raw_W1"] < 1e-5 and err["randrm_vs_raw_W1"] < 1e-5
    assert err["rawsn_read_vs_raw"] < 1e-6 and err["rawsn_fro_ratio"] > 1.0 and err["x2_raw_self"] < 1e-6
    assert err["fro_rawr_vs_span"] < 1e-5 and err["fro_rawr_vs_null"] < 1e-5 and err["fro_randF_vs_raw"] < 1e-5 and err["dose_scaling"] < 1e-3
    return err, len(names)


if __name__ == "__main__":
    print(selftest())
