"""ZJ5 (wave 37): validate the exact linear-attention formulas.  Library: exact algebra of the gated delta rule (kernel orientation) plus a kernel wrapper.
Registration: [record ZJ5, not released].  Pure torch; the algebra functions are tested against brute-force replays by `selftest()` (random tensors, CPU or GPU).

Kernel orientation (HF Qwen3.5 torch_recurrent_gated_delta_rule, fla chunk kernel; per value head; q, k L2-normalised with eps 1e-6, q also divided by sqrt(d_k)):
    S <- alpha S ;  d = beta (v - S^T k) ;  S <- S + k d^T ;  o = S^T q            S [dk, dv]
i.e. S_t = A_t S_{t-1} + beta_t k_t v_t^T with A_t = alpha_t (I - beta_t k_t k_t^T) (symmetric, acts on the key side).  alpha, beta, k, v, q depend on the layer input only.
Closed forms (derived in [record, not released] section 1, re-derived in the ZJ5 doc):
  adjoint query        qt(t -> s-1) = A_s A_{s+1} ... A_t q_t           (apply A_t first)
  single-layer edit    an edit dS of the state before token s changes the same layer's read at t >= s by  dS^T qt(t -> s-1)
  effective attention  a(t,i) = beta_i k_i^T qt(t -> i),  o_t = M_s^T qt(t->s) + sum_{i>s} a(t,i) v_i   with   qt(t -> i) = A_{i+1} ... A_t q_t
  token deletion       beta_i -> 0 in this layer changes the read at t by  -u_i (k_i^T qt(t -> i)) = -a(t,i) (v_i - vhat_i),  u_i = beta_i (v_i - vhat_i),  vhat_i = alpha_i S_{i-1}^T k_i
"""
from __future__ import annotations
import torch
import torch.nn.functional as F

EPS = 1e-6


def unit(x):
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + EPS)


def prep(q, k, g, beta):
    """raw kernel args of one row [T,H,*] -> (q scaled unit, k unit, alpha, beta) fp32"""
    q, k = unit(q.float()), unit(k.float())
    return q / q.shape[-1] ** 0.5, k, g.float().exp(), beta.float()


def adjoint_tail(q, k, al, be):
    """qt[t] = A_0 A_1 ... A_t q_t for t in [0, n): the adjoint query of an edit placed just before token 0 of the chunk.  q, k [n,H,dk] (prepped), al, be [n,H]."""
    V = q.clone()
    for i in range(q.shape[0] - 1, -1, -1):
        Vi = V[i:]
        coef = (Vi * k[i]).sum(-1, keepdim=True)
        V[i:] = al[i][None, :, None] * (Vi - be[i][None, :, None] * k[i][None] * coef)
    return V


def read_row(q, k, al, be, t):
    """kq[j] = k_j^T qt(t -> j) for j = 0..t (qt(t -> j) = A_{j+1} ... A_t q_t), shape [t+1,H].  a(t,j) = be[j] * kq[j]."""
    r = q[t].clone()
    out = torch.empty(t + 1, q.shape[1], device=q.device, dtype=q.dtype)
    for j in range(t, -1, -1):
        c = (k[j] * r).sum(-1)
        out[j] = c
        r = al[j][:, None] * (r - be[j][:, None] * k[j] * c[:, None])
    return out


def decay_to_read(al, t):
    """G[j] = prod_{s=j+1..t} alpha_s per head, shape [t+1,H] (decay applied to a write at j before it is read at t)"""
    G = torch.ones(t + 1, al.shape[1], device=al.device, dtype=al.dtype)
    for j in range(t - 1, -1, -1):
        G[j] = G[j + 1] * al[j + 1]
    return G


@torch.no_grad()
def replay(q, k, v, al, be, S0, keep_u=False):
    """exact fp32 sequential replay of one layer for R rows that share the parameters of one host run.  S0 [R,H,dk,dv]; q,k [n,H,dk] (prepped); v [n,H,dv]; al, be [n,H].
    Returns o [R,n,H,dv] (and u [R,n,H,dv], u_t = beta_t (v_t - alpha_t S_{t-1}^T k_t), the net write)."""
    S = S0.clone()
    o, U = [], []
    for t in range(q.shape[0]):
        S = S * al[t][None, :, None, None]
        kv = torch.einsum("rhkv,hk->rhv", S, k[t])
        d = be[t][None, :, None] * (v[t][None] - kv)
        S = S + k[t][None, :, :, None] * d[:, :, None, :]
        o.append(torch.einsum("rhkv,hk->rhv", S, q[t]))
        if keep_u:
            U.append(d)
    o = torch.stack(o, 1)
    return (o, torch.stack(U, 1)) if keep_u else o


def gnorm(o, z, w, eps):
    """Qwen3_5RMSNormGated per head: w * o * rsqrt(mean(o^2) + eps) * silu(z); o, z [..., H, dv], w [dv]"""
    o = o.float()
    return w.float() * (o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + eps)) * F.silu(z.float())


def eff(vec, ohost):
    """first-order effect of a change `vec` [...,H,dv] of the pre-norm head outputs on the layer output, around the host read ohost [H,dv]: the gated RMS norm divides by rms(o) and
    removes the component along o, so per head ||P_perp vec|| / rms(o);  aggregated sqrt(sum_h ...)"""
    rms = ohost.pow(2).mean(-1).add(EPS).sqrt()
    oh = ohost / ohost.norm(dim=-1, keepdim=True).clamp_min(1e-30)
    perp = vec - (vec * oh).sum(-1, keepdim=True) * oh
    return ((perp.norm(dim=-1) / rms) ** 2).sum(-1).sqrt()


def eff_s(s, ohost):
    """the same aggregation for a per-head scalar score s [...,H]"""
    rms = ohost.pow(2).mean(-1).add(EPS).sqrt()
    return ((s / rms) ** 2).sum(-1).sqrt()


def ranks(x):
    """average ranks (ties share) of a 1-D tensor / array, torch"""
    x = torch.as_tensor(x).double()
    order = x.argsort()
    r = torch.empty_like(x)
    r[order] = torch.arange(len(x), dtype=torch.double)
    for u in x.unique():
        m = x == u
        if int(m.sum()) > 1:
            r[m] = r[m].mean()
    return r


# ------------------------------------------------------------------------------------------------------------------ kernel wrapper
class KW:
    cur = None        # layer index of the linear module that is running (set by a forward pre-hook)
    pre = None        # callable (layer, kwargs) -> kwargs, may replace beta (token deletion)
    cb = None         # callable (layer, query, key, value, kwargs, S0, out) called after every chunk call
    want_s0 = False   # clone initial_state before the call and hand it to cb
    hooks = []


def install(QM, lin):
    """wrap QM.torch_chunk_gated_delta_rule (whatever it currently dispatches to: fla chunk or the HF torch version) and set KW.cur through pre-hooks on the linear modules"""
    for h in KW.hooks:
        h.remove()
    KW.hooks = [mod.register_forward_pre_hook(lambda m, a, kw: setattr(KW, "cur", m.layer_idx), with_kwargs=True) for mod in lin.values()]
    f = QM.torch_chunk_gated_delta_rule

    def g(query, key, value, *a, **kw):
        if KW.pre is not None:
            kw = KW.pre(KW.cur, kw)
        S0 = None
        if KW.cb is not None and KW.want_s0 and kw.get("initial_state") is not None:
            S0 = kw["initial_state"].detach().clone()
        out = f(query, key, value, *a, **kw)
        if KW.cb is not None:
            KW.cb(KW.cur, query, key, value, kw, S0, out)
        return out
    QM.torch_chunk_gated_delta_rule = g


# ------------------------------------------------------------------------------------------------------------------ self test
def selftest(dev="cpu", seed=0):
    """random layer: check (1) edit closed form == replay difference, (2) deletion closed form == replay with beta_i = 0, (3) a(t,i) decomposition == replay, (4) decay_to_read.
    Returns the max relative errors (float64)."""
    torch.manual_seed(seed)
    n, H, dk, dv, R = 24, 3, 16, 12, 4
    dt = torch.float64
    q = unit(torch.randn(n, H, dk, dtype=dt, device=dev)) / dk ** 0.5
    k = unit(torch.randn(n, H, dk, dtype=dt, device=dev))
    v = torch.randn(n, H, dv, dtype=dt, device=dev)
    al = torch.rand(n, H, dtype=dt, device=dev) * 0.4 + 0.6
    be = torch.rand(n, H, dtype=dt, device=dev)
    S0 = torch.randn(R, H, dk, dv, dtype=dt, device=dev)
    dS = torch.randn(R, H, dk, dv, dtype=dt, device=dev)
    rep = lambda S, b=be: replay(q, k, v, al, b, S)  # noqa: E731
    err = {}
    # (1)
    d_rep = rep(S0 + dS) - rep(S0)
    Qt = adjoint_tail(q, k, al, be)
    d_pred = torch.einsum("rhkv,thk->rthv", dS, Qt)
    err["edit"] = ((d_rep - d_pred).norm() / d_rep.norm()).item()
    # (3) o_t = S0^T qt(t -> -1) + sum_i a(t,i) v_i
    t = n - 1
    kq = read_row(q, k, al, be, t)
    a = be[: t + 1] * kq
    o_dec = torch.einsum("rhkv,hk->rhv", S0, Qt[t]) + torch.einsum("jh,jhv->hv", a, v[: t + 1])[None]
    o_ref = rep(S0)[:, t]
    err["decomp"] = ((o_dec - o_ref).norm() / o_ref.norm()).item()
    # (2) deletion of token i
    _, U = replay(q, k, v, al, be, S0, keep_u=True)
    worst = 0.0
    for i in (0, 5, 11, 20):
        b2 = be.clone()
        b2[i] = 0
        d_act = (rep(S0, b2) - rep(S0))[:, t]
        d_cf = -U[:, i] * kq[i][None, :, None]
        worst = max(worst, ((d_act - d_cf).norm() / d_act.norm()).item())
    err["delete"] = worst
    # (4)
    G = decay_to_read(al, t)
    err["decay"] = max((G[j] - torch.prod(al[j + 1: t + 1], 0)).abs().max().item() for j in range(t))
    return err


if __name__ == "__main__":
    print(selftest())
