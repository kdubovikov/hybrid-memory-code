"""Mamba2 (SSD, HF `Mamba2Mixer`) state access: capture, exact replay, split-at-p state writes ([record deltarule_mamba2, not released]).

The HF mixer (transformers 5.22.1, torch path) runs its SSM through the module-level `mamba2_chunk_scan(x, dt, A, B, C,
chunk_size, D, dt_bias, initial_states, dt_softplus, dt_limit, return_final_states)`, looked up at call time. `hooked()`
swaps it for a wrapper (as gdn.hooked does for the delta-rule kernels), so no copy of `torch_forward` is needed: a
state write at p splits the call into [0, p) and [p, T) and passes the edited state as `initial_states`.

Recurrence per head h (xarch convention: d = e^{ΔA}, u = 0, write key ΔB, query C, value x, plus the skip D·x):
    S_t = e^{Δ_t A_h} S_{t-1} + (Δ_t B_t) x_tᵀ,   y_t = S_tᵀ C_t + D_h x_t        S ∈ R^{N×P} (key-major, as gdn.py)
HF stores the state as [B, H, P, N]; every fn(S) here sees and returns the canonical [B, H, N, P] (fp32).
Use HF's Mamba2ForCausalLM explicitly: fla registers its own `mamba2` class over the Auto mapping.
"""
from __future__ import annotations
import contextlib

import torch
import torch.nn.functional as F
import transformers.models.mamba2.modeling_mamba2 as M


def mixers(model) -> dict[int, torch.nn.Module]:
    return {m.layer_idx: m for m in model.modules() if type(m).__name__ == "Mamba2Mixer"}


def canon(c):
    """Captured call -> fp32 (q, k, v, g, D): q = C [B,H,T,N], k = Δ·B [B,H,T,N], v = x [B,H,T,P], g = Δ·A [B,H,T]."""
    x, dt, A, Bm, Cm = c["x"].float(), c["dt"].float(), c["A"].float(), c["B"].float(), c["C"].float()
    H = x.shape[2]
    if c["dt_bias"] is not None:
        dt = dt + c["dt_bias"].float()
    if c["dt_softplus"]:
        dt = F.softplus(dt)
    dt = dt.clamp(min=c["dt_limit"][0], max=c["dt_limit"][1])
    Bm = Bm.repeat_interleave(H // Bm.shape[2], dim=2)
    Cm = Cm.repeat_interleave(H // Cm.shape[2], dim=2)
    q = Cm.transpose(1, 2)
    k = (Bm * dt[..., None]).transpose(1, 2)
    v = x.transpose(1, 2)
    g = (dt * A).transpose(1, 2)
    return q, k, v, g, c["D"].float()


def recur(q, k, v, g, positions=(), initial_state=None):
    """Sequential fp32 replay: o [B,H,T,P] = S_tᵀ q_t (without D·x), final S, {t: S_t} (state after token t)."""
    Bz, H, T, N = k.shape
    S = torch.zeros(Bz, H, N, v.shape[-1], device=v.device) if initial_state is None else initial_state.float()
    o, kept = [], {}
    for t in range(T):
        S = S * g[:, :, t].exp()[..., None, None] + k[:, :, t, :, None] * v[:, :, t, None, :]
        o.append(torch.einsum("bhn,bhnp->bhp", q[:, :, t], S))
        if t in positions:
            kept[t] = S.clone()
    return torch.stack(o, 2), S, kept


def states(c, positions):
    return recur(*canon(c)[:4], positions=set(positions))[2]


@contextlib.contextmanager
def hooked(model, capture=(), writes=None, mode=None):
    """As gdn.hooked: got[l] = captured call (+ "out", the scan output incl. D·x) for l in capture; writes[l] = [(p, fn)]:
    the state after the first p tokens is replaced by fn(S) (canonical [B,H,N,P], fp32) before token p."""
    mx = mixers(model)
    writes, got, cur = writes or {}, {}, {"l": None}
    orig = M.mamba2_chunk_scan

    def pre(m, args, kwargs):
        cur["l"] = m.layer_idx

    def scan(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, initial_states=None, dt_softplus=False,
             dt_limit=(0.0, float("inf")), return_final_states=False, **kw):
        l = cur["l"]
        if l in capture:
            got[l] = {"x": hidden_states.detach(), "dt": dt.detach(), "A": A.detach(), "B": B.detach(), "C": C.detach(),
                      "D": D.detach(), "dt_bias": None if dt_bias is None else dt_bias.detach(),
                      "dt_softplus": dt_softplus, "dt_limit": tuple(dt_limit)}
        args = dict(chunk_size=chunk_size, D=D, dt_bias=dt_bias, dt_softplus=dt_softplus, dt_limit=dt_limit, **kw)
        if not writes.get(l):
            res = orig(hidden_states, dt, A, B, C, initial_states=initial_states,
                       return_final_states=return_final_states, **args)
            if l in capture:
                got[l]["out"] = (res[0] if return_final_states else res).detach()
            return res
        T = hidden_states.shape[1]
        outs, S, p0 = [], initial_states, 0
        for p, fn in sorted(writes[l], key=lambda w: w[0]) + [(T, None)]:
            if p > p0:
                o, S = orig(hidden_states[:, p0:p], dt[:, p0:p], A, B[:, p0:p], C[:, p0:p], initial_states=S,
                            return_final_states=True, **args)
                outs.append(o)
            if fn is not None:
                if S is None:
                    Bz, _, H, P = hidden_states.shape
                    S = torch.zeros(Bz, H, P, B.shape[-1], device=hidden_states.device)
                S = fn(S.float().transpose(-1, -2)).transpose(-1, -2).contiguous()
            p0 = p
        out = torch.cat(outs, 1)
        if l in capture:
            got[l]["out"] = out.detach()
        return (out, S) if return_final_states else out

    hs = [m.register_forward_pre_hook(pre, with_kwargs=True) for m in mx.values()]
    M.mamba2_chunk_scan = scan
    try:
        yield got
    finally:
        M.mamba2_chunk_scan = orig
        for h in hs:
            h.remove()
