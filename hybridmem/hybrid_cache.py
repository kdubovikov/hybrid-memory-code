"""ZH3 (wave 35): family-generic plumbing for the conv/state split at other scale and family.  Library (cluster only).
Qwen3.5 (chat model; reuses hybridmem.state_swap kernels / loader) and Olmo-Hybrid-7B (base model; kernels copied from pub30_zc3_main.py).
Both use the plain HF transformers 5.22 cache: cache.layers[l].recurrent_states[0] (state S) and cache.layers[l].conv_states[0] (conv window, 4 columns,
channels [q|k|v]); the next token's 4-tap window reads columns 1-3 plus itself (ZG1 Addendum B)."""
from __future__ import annotations
import functools, sys
from pathlib import Path
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import state_swap as Z                     # noqa: E402  (imports the qwen3_5 modeling module)
import transformers.models.olmo_hybrid.modeling_olmo_hybrid as OM   # noqa: E402

CALLS = {"conv_fn": 0, "conv_upd": 0}


def family(name):
    return "olmo" if "olmo" in name.lower() else "qwen"


def _chain(f):
    out = []
    while f is not None:
        out.append(f)
        f = getattr(f, "__wrapped__", None)
    return out


_OREF = dict(fn=OM.causal_conv1d_fn, upd=OM.causal_conv1d_update, chunk=OM.torch_chunk_gated_delta_rule, rec=OM.torch_recurrent_gated_delta_rule)
_OTORCH = {k: _chain(v)[-1] for k, v in _OREF.items()}


def install(fam, mode):
    """mode 'torch': HF reference implementations; 'fla': fla causal-conv (prefill and single-token update through fla's kernel on [state ++ new]) and the HF
    dispatcher for the delta rule (fla chunk / fused-recurrent when importable)."""
    if fam == "qwen":
        Z.install(mode)
        return
    if mode == "torch":
        OM.causal_conv1d_fn, OM.causal_conv1d_update = _OTORCH["fn"], _OTORCH["upd"]
        OM.torch_chunk_gated_delta_rule, OM.torch_recurrent_gated_delta_rule = _OTORCH["chunk"], _OTORCH["rec"]
        return
    from fla.modules.causal_conv1d import causal_conv1d as fc

    def conv_fn(hidden_states, weight, bias=None, activation=None, **kw):
        CALLS["conv_fn"] += 1
        y, _ = fc(hidden_states.transpose(1, 2).contiguous(), weight, bias, activation=activation)
        return y.transpose(1, 2).contiguous()

    def conv_upd(hidden_states, conv_state, weight, bias=None, activation=None):
        CALLS["conv_upd"] += 1
        T = hidden_states.shape[-1]
        n = conv_state.shape[-1]
        cat = torch.cat([conv_state, hidden_states], dim=-1)
        conv_state.copy_(cat[:, :, -n:])
        y, _ = fc(cat.transpose(1, 2).contiguous(), weight, bias, activation=activation)
        return y.transpose(1, 2)[:, :, -T:].contiguous()
    OM.causal_conv1d_fn, OM.causal_conv1d_update = conv_fn, conv_upd
    OM.torch_chunk_gated_delta_rule, OM.torch_recurrent_gated_delta_rule = _OREF["chunk"], _OREF["rec"]


def fla_calls(fam):
    return dict(Z.CALLS) if fam == "qwen" else dict(CALLS)


def load(name):
    return Z.load(name)           # AutoModelForCausalLM, fp32, cuda, eval


def lin_layers(m):
    cfg = getattr(m.config, "text_config", m.config)
    return [i for i, t in enumerate(cfg.layer_types) if t == "linear_attention"]


def S_of(cache, l):
    return cache.layers[l].recurrent_states[0]


def set_S(cache, l, x):
    cache.layers[l].recurrent_states[0] = x


def C_of(cache, l):
    return cache.layers[l].conv_states[0]
