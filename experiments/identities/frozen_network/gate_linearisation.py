"""pub41 ZN3 library (wave 41, audit E3): gate linearisation in Qwen3.5 (and, in experiments/identities/frozen_network/run_mamba2.py, in Mamba2).  Registration: [record ZN3, not released].
Extends hybridmem.freeze_replay's freeze / replay hooks (single-token forward at the read position, run once with FZ.mode = 'rec' on a RECORD arm, then every other arm with FZ.mode = 'rep') with two MLP
operations that use the RECORDED gate pre-activation z_h and up-projection u_h of the record arm:
  zl  (GL)  the gate ACTIVATION is replaced by its first-order Taylor expansion about the record arm: a = silu(z_h) + silu'(z_h) (z - z_h), with z = gate_proj(x) live; up_proj, down_proj and the product
            gate * up stay live (so the bilinear term (a' dz)(du) is NOT removed).
  ml        the whole SwiGLU MLP is replaced by its first-order Taylor expansion about the record arm: down_proj(a_h u_h + silu'(z_h) dz u_h + a_h du), du = up_proj(x) - u_h.
Everything else (attention, linear-attention reads, gated norms, RMSNorm scales) is live unless FZ.on also names its freeze kind: attn gn rd ln (hybridmem.freeze_replay).
Conditions (FZ.on sets):  N0 = nothing (no hooks);  GL = {zl};  ML = {ml};  O2 = every freeze kind except mlp (only the MLPs respond, ZL1's O2);  O2L = O2 + {zl};  N7L = O2 + {ml}
(everything but the MLPs frozen at the record arm and the MLPs replaced by their first-order Taylor expansion: the network is then exactly linear in the swap, which is the identity check of the ml hook).
Record arm: the host for every condition except GLm (GL about the half-dose joint swap Jh: the same zl operation with the record taken from the live Jh run).
A record with batch 1 is broadcast over the rows of a replay (lists: one host row, many arms)."""
from __future__ import annotations
import torch
from hybridmem import freeze_replay as FZL
from hybridmem.freeze_replay import FZ, _put, _get, _bc

ALLK = FZL.ALLK
O2K = ALLK - {"mlp"}
ON = {"N0": frozenset(), "GL": frozenset({"zl"}), "ML": frozenset({"ml"}), "O2": O2K, "O2L": O2K | {"zl"}, "N7L": O2K | {"ml"}}
EXTRA_COUNT = ("mlpz", "mlpu")


def reset():
    FZL.reset()
    for k in EXTRA_COUNT:
        FZ.count[k] = 0


def begin_rec(on):
    FZ.rec = {}
    FZ.on = frozenset(on)
    FZ.manual = "attn" in FZ.on
    FZ.mode = "rec"


def begin_rep(on=None):
    if on is not None:
        FZ.on = frozenset(on)
        FZ.manual = "attn" in FZ.on
    FZ.mode = "rep"


def stop():
    FZL.stop()


def dsilu(z):
    """derivative of silu"""
    s = torch.sigmoid(z)
    return s * (1.0 + z * (1.0 - s))


def lin_gate(z, zh):
    """first-order Taylor expansion of silu about zh, evaluated at z"""
    return torch.nn.functional.silu(zh) + dsilu(zh) * (z - zh)


def mlp_forward(mlp, x, z_h=None, u_h=None, mode="live"):
    """SwiGLU MLP of a Qwen3.5 / Olmo layer with the gate treated as `mode`: live | zl | ml (the recorded z_h, u_h are used by zl and ml)."""
    z = mlp.gate_proj(x)
    u = mlp.up_proj(x)
    if mode == "live":
        return mlp.down_proj(mlp.act_fn(z) * u)
    zh = _bc(z_h, z.shape[0]).to(z.dtype)
    if mode == "zl":
        return mlp.down_proj(lin_gate(z, zh) * u)
    uh = _bc(u_h, u.shape[0]).to(u.dtype)
    ah = mlp.act_fn(zh)
    dz = z - zh
    return mlp.down_proj(ah * uh + dsilu(zh) * dz * uh + ah * (u - uh))


def _mlp_hook(layers):
    for l, layer in enumerate(layers):
        mlp = layer.mlp
        prev = mlp.forward           # hybridmem.freeze_replay's patched forward (identity outside the hooked T = 1 passes)

        def mlp_fwd(x, mlp=mlp, prev=prev, l=l):
            if FZ.mode is None or x.shape[1] != 1:
                return prev(x)
            if FZ.mode == "rec":
                z = mlp.gate_proj(x)
                u = mlp.up_proj(x)
                a = mlp.act_fn(z)
                _put("mlp", l, a)
                _put("mlpz", l, z)
                _put("mlpu", l, u)
                return mlp.down_proj(a * u)
            on = FZ.on
            if "ml" in on:
                return mlp_forward(mlp, x, _get("mlpz", l), _get("mlpu", l), "ml")
            if "zl" in on:
                return mlp_forward(mlp, x, _get("mlpz", l), None, "zl")
            return prev(x)
        mlp.forward = mlp_fwd


def install(m, QM, lin_layers):
    """Qwen3.5: ZL1's hooks plus the ZN3 MLP operations (call after the fla install, as ZL1 / ZM1)."""
    FZL.install(m, QM, lin_layers)
    base = m.model.language_model if hasattr(m.model, "language_model") else m.model
    for k in EXTRA_COUNT:
        FZ.count[k] = 0
    layers = list(base.layers)
    acts = {type(layer.mlp.act_fn).__name__ for layer in layers}
    assert acts <= {"SiLUActivation", "SiLU"}, acts          # dsilu is the derivative of silu
    _mlp_hook(layers)


def mix(hs, ds, lam):
    """recurrent-state mixing hs + lam (ds - hs); lam float (1.0 returns ds exactly)"""
    if isinstance(lam, float) and lam == 1.0:
        return ds.clone()
    return (hs + lam * (ds - hs)).clone()


if __name__ == "__main__":
    print("ON", {k: sorted(v) for k, v in ON.items()})
    # CPU self-check of the Taylor helpers (no model): lin_gate agrees with silu to first order, ml equals live to first order
    torch.manual_seed(0)
    z = torch.randn(1000, dtype=torch.float64)
    for eps in (1e-1, 1e-2, 1e-3):
        dz = eps * torch.randn(1000, dtype=torch.float64)
        err = (lin_gate(z + dz, z) - torch.nn.functional.silu(z + dz)).abs().max().item()
        print("eps", eps, "max |lin - silu|", err, "ratio to eps^2", err / eps ** 2)
