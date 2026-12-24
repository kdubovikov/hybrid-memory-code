"""NLB-80: model keys for the scale run, MoE (qwen3_5_moe) kernel install, hub shim for the local model copies.
Imports the frozen rebuild_prompts unchanged and only ADDS keys to D.MODELS (model-key edit named in the registration).  Cluster only."""
from hybridmem import paths
import functools, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D       # noqa: E402

SCR = str(paths.SCRATCH)
LOCAL = {"q27b": SCR + "/models/Qwen3.5-27B", "q35m": SCR + "/models/Qwen3.6-35B-A3B"}
HUBNAME = {"q08b": "Qwen/Qwen3.5-0.8B", "q2b": "Qwen/Qwen3.5-2B"}
D.MODELS.update(dict(HUBNAME, **LOCAL))                 # Engine loads these names directly (hub names offline via HF_HOME, local dirs by path)
SHIM = SCR + "/tail_replay_large/hubshim/"   # build-time only: D.build globs HUB + 'models--<name with -->/snapshots/*'
PARAMS_B = {"q08b": 0.8, "q2b": 2.0, "q4b": 4.0, "q9b": 9.0, "q27b": 27.0, "q35m": 35.0}
ALL_KEYS = ["q08b", "q2b", "q4b", "q9b", "q27b", "q35m"]

_MOE = {"done": False}
CALLS = {"conv_fn": 0, "conv_upd": 0, "chunk": 0, "rec": 0}


def install_moe():
    """Same fla install as hybridmem.state_swap.install('fla') but for the qwen3_5_moe modeling module (fla causal conv for prefill and single-token update; HF dispatcher for the delta rule)."""
    if _MOE["done"]:
        return
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as QM
    from fla.modules.causal_conv1d import causal_conv1d as fc

    def conv_fn(hidden_states, weight, bias=None, activation=None, **kw):
        CALLS["conv_fn"] += 1
        y, _ = fc(hidden_states.transpose(1, 2).contiguous(), weight, bias, activation=activation)
        return y.transpose(1, 2).contiguous()

    def conv_upd(hidden_states, conv_state, weight, bias=None, activation=None):
        import torch
        CALLS["conv_upd"] += 1
        T = hidden_states.shape[-1]
        n = conv_state.shape[-1]
        cat = torch.cat([conv_state, hidden_states], dim=-1)
        conv_state.copy_(cat[:, :, -n:])
        y, _ = fc(cat.transpose(1, 2).contiguous(), weight, bias, activation=activation)
        return y.transpose(1, 2)[:, :, -T:].contiguous()

    def counted(name, f):
        @functools.wraps(f)
        def g(*a, **k):
            CALLS[name] += 1
            return f(*a, **k)
        return g
    QM.causal_conv1d_fn, QM.causal_conv1d_update = conv_fn, conv_upd
    QM.torch_chunk_gated_delta_rule = counted("chunk", QM.torch_chunk_gated_delta_rule)
    QM.torch_recurrent_gated_delta_rule = counted("rec", QM.torch_recurrent_gated_delta_rule)
    _MOE["done"] = True


def make_shim(mk):
    """symlink hubshim/models--local--<dir>/snapshots/main -> local model dir; returns the name for D.build"""
    p = Path(LOCAL[mk])
    d = Path(SHIM) / f"models--local--{p.name}" / "snapshots"
    d.mkdir(parents=True, exist_ok=True)
    if not (d / "main").exists():
        (d / "main").symlink_to(p)
    return f"local/{p.name}"
