"""pub39 ZL1 library (wave 39, audit E1): freeze-and-replay hooks for the nonlinearity-locus arm (N), neutral forced prefixes for the feedback clamp (F), and small helpers.
Registration: [record ZL1, not released].  Cluster only for the model parts (the hooks are plain torch; `python hybridmem/freeze_replay.py` runs a CPU-free import check only).

FREEZE / REPLAY.  A single-token forward at the read position (T = 1, cache from before) is run once with FZ.mode = 'rec' on the HOST arm (every component below records its value at the read
position), then every other arm runs with FZ.mode = 'rep' and the components named in FZ.on take the host's recorded value instead of their own:
  attn  softmax attention probabilities (every full-attention layer; the value path stays live)                                         [N1]
  mlp   act_fn(gate_proj(x)) inside every MLP (the up_proj path and down_proj stay live)                                               [N2]
  gn    the gated RMSNorm of every linear-attention layer: rstd (the 1 / rms(o) scale) and silu(z)                                     [N3]
  rd    read geometry of every token mixer: the linear layers' q, k, v (post short conv), g, beta fed to the delta rule, and the softmax
        layers' output sigmoid-gate (the gate half of q_proj)                                                                         [N5]
  ln    the RMSNorm scale rstd of input_layernorm, post_attention_layernorm and the final norm                                        [N6]
Conditions (Addendum 1 adds N8 = {rd}, N9 = {ln} and O1..O5 = everything frozen except one group: O1 attn live, O2 mlp live, O3 gn live, O4 rd live, O5 ln live): N0 = nothing, N1 = {attn}, N2 = {mlp}, N3 = {gn}, N4 = {attn, mlp, gn}, N5 = N4 + {rd}, N6 = N4 + {ln}, N7 = N5 + N6.  With N7 every downstream map from a layer's read change
to the final residual is linear (identity checked: sum of single-layer final-residual changes = joint change), so N7 is the exact linearisation.
Recorded tensors have a leading batch dimension; a record with batch 1 is broadcast over the rows of a replay (lists: one host row, many arms)."""
from __future__ import annotations
import torch
import torch.nn.functional as F

KINDS = ("attn", "mlp", "gn", "rd", "ln")
COND = {"N0": frozenset(), "N1": frozenset({"attn"}), "N2": frozenset({"mlp"}), "N3": frozenset({"gn"}),
        "N4": frozenset({"attn", "mlp", "gn"}), "N5": frozenset({"attn", "mlp", "gn", "rd"}), "N6": frozenset({"attn", "mlp", "gn", "ln"}),
        "N7": frozenset({"attn", "mlp", "gn", "rd", "ln"})}
ALLK = frozenset(KINDS)
# Addendum 1 (pre-scoring): freeze-alone for the two groups N1-N3 did not cover, and the "only X live" family (everything else frozen; the audit's only_X closure style)
COND.update({"N8": frozenset({"rd"}), "N9": frozenset({"ln"}),
             "O1": ALLK - {"attn"}, "O2": ALLK - {"mlp"}, "O3": ALLK - {"gn"}, "O4": ALLK - {"rd"}, "O5": ALLK - {"ln"}})
CONDS = list(COND)

NEUTRAL = {"digits": "1 2 3 4 5", "number": "2024 1998 2011", "bullets": "\n\n- - - -", "name": ' "John Smith"', "code": "\n```\n```\n"}
NEUTRAL_ORDER = ["digits", "number", "bullets", "name", "code"]
# Addendum 3 (pre-scoring, pilot rows only): second-round candidates that keep a sentence going (punctuation, initials, a first name + surname)
NEUTRAL.update({"ellipsis": " ... ... ... ...", "dash": " \u2014 \u2014 \u2014 \u2014", "paren": " ( ( ( (", "initials": " J. K. M. R.", "name2": ' "Alex Martin"'})
NEUTRAL_ORDER2 = ["ellipsis", "dash", "paren", "initials", "name2"]
NEUTRAL_ALL = NEUTRAL_ORDER + NEUTRAL_ORDER2


def neutral_ids(tok, name, n=4):
    ids = tok(NEUTRAL[name], add_special_tokens=False).input_ids
    assert len(ids) >= n, (name, ids)
    return ids[:n]


class FZ:
    mode = None            # None | 'rec' | 'rep'
    on = frozenset()
    manual = False         # explicit attention path (needed for recording / replaying probabilities)
    rec = {}
    cur = None             # layer index of the running linear module
    T = None               # sequence length of the running linear module's input
    hfin = None            # input of the final norm at the last position (kept in every hooked forward)
    count = {k: 0 for k in KINDS}


def reset():
    FZ.mode, FZ.on, FZ.manual, FZ.rec, FZ.hfin = None, frozenset(), False, {}, None
    FZ.count = {k: 0 for k in KINDS}


def start_rec(cond):
    FZ.rec = {}
    FZ.on = COND[cond]
    FZ.manual = "attn" in FZ.on
    FZ.mode = "rec"


def start_rep(cond=None):
    if cond is not None:
        FZ.on = COND[cond]
        FZ.manual = "attn" in FZ.on
    FZ.mode = "rep"


def stop():
    FZ.mode = None
    FZ.manual = False


def _bc(r, like_batch):
    if r.shape[0] == like_batch:
        return r
    assert r.shape[0] == 1, (r.shape, like_batch)
    return r.expand(like_batch, *r.shape[1:])


def _put(kind, key, val):
    FZ.rec[(kind, key)] = val.detach().clone() if torch.is_tensor(val) else tuple(v.detach().clone() for v in val)


def _get(kind, key):
    FZ.count[kind] += 1
    return FZ.rec[(kind, key)]


def install(m, QM, lin_layers):
    """Hook a Qwen3.5 model.  QM = transformers.models.qwen3_5.modeling_qwen3_5 (the module whose kernel entry points the model calls; call after the fla install).
    lin_layers: sorted layer indices of the linear-attention layers."""
    base = m.model.language_model if hasattr(m.model, "language_model") else m.model
    layers = list(base.layers)
    # ---- attention probabilities (T = 1 only; everything else goes through the model's own attention function)
    inst = QM.ALL_ATTENTION_FUNCTIONS
    orig_get = inst.get_interface

    def get_interface(impl, default):
        f0 = orig_get(impl, default)

        def f(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kw):
            if FZ.mode is None or not FZ.manual or query.shape[2] != 1:
                return f0(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling, **kw)
            ks = QM.repeat_kv(key, module.num_key_value_groups)
            vs = QM.repeat_kv(value, module.num_key_value_groups)
            w = torch.matmul(query, ks.transpose(2, 3)) * scaling
            if attention_mask is not None:
                am = attention_mask
                if am.dtype == torch.bool:
                    w = w.masked_fill(~am[:, :, :, :ks.shape[2]], float("-inf"))
                else:
                    w = w + am[:, :, :, :ks.shape[2]]
            p = torch.softmax(w, -1, dtype=torch.float32).to(query.dtype)
            l = module.layer_idx
            if FZ.mode == "rec":
                _put("attn", l, p)
            elif "attn" in FZ.on:
                p = _bc(_get("attn", l), p.shape[0]).to(p.dtype)
            out = torch.matmul(p, vs).transpose(1, 2).contiguous()
            return out, None
        return f
    inst.get_interface = get_interface

    for l, layer in enumerate(layers):
        # ---- MLP gate activation
        mlp = layer.mlp
        f_mlp = mlp.forward

        def mlp_fwd(x, mlp=mlp, f_mlp=f_mlp, l=l):
            if FZ.mode is None or x.shape[1] != 1:
                return f_mlp(x)
            a = mlp.act_fn(mlp.gate_proj(x))
            if FZ.mode == "rec":
                _put("mlp", l, a)
            elif "mlp" in FZ.on:
                a = _bc(_get("mlp", l), a.shape[0]).to(a.dtype)
            return mlp.down_proj(a * mlp.up_proj(x))
        mlp.forward = mlp_fwd
        # ---- residual RMSNorm scales
        for nm, mod in (("in", layer.input_layernorm), ("post", layer.post_attention_layernorm)):
            _wrap_rms(mod, f"{l}{nm}")
        if l in lin_layers:
            la = layer.linear_attn
            def pre_hook(mod, args, kw, l=l):
                FZ.cur = l
                FZ.T = (args[0] if args else kw["hidden_states"]).shape[1]
                return None
            la.register_forward_pre_hook(pre_hook, with_kwargs=True)
            nrm = la.norm
            f_n = nrm.forward
            H = la.num_v_heads

            def n_fwd(hidden_states, gate, nrm=nrm, f_n=f_n, H=H, l=l):
                if FZ.mode is None or FZ.T != 1:
                    return f_n(hidden_states, gate)
                dt = hidden_states.dtype
                h32 = hidden_states.to(torch.float32)
                rstd = torch.rsqrt(h32.pow(2).mean(-1, keepdim=True) + nrm.variance_epsilon)
                a = F.silu(gate.to(torch.float32))
                N = h32.shape[0]
                B = N // H
                if FZ.mode == "rec":
                    _put("gn", l, (rstd.view(B, H, 1), a.view(B, H, -1)))
                elif "gn" in FZ.on:
                    r0, a0 = _get("gn", l)
                    rstd = _bc(r0, B).reshape(N, 1)
                    a = _bc(a0, B).reshape(N, -1)
                out = nrm.weight * (h32 * rstd).to(dt)
                out = out * a
                return out.to(dt)
            nrm.forward = n_fwd
        else:
            attn = layer.self_attn
            hd = attn.head_dim

            def q_hook(mod, args, out, l=l, hd=hd):
                if FZ.mode is None or out.shape[1] != 1:
                    return None
                B = out.shape[0]
                v = out.reshape(B, 1, -1, hd * 2)
                if FZ.mode == "rec":
                    _put("rd", ("sg", l), v[..., hd:])
                    return None
                if "rd" in FZ.on:
                    v2 = v.clone()
                    v2[..., hd:] = _bc(_get("rd", ("sg", l)), B).to(v2.dtype)
                    return v2.reshape(out.shape)
                return None
            attn.q_proj.register_forward_hook(q_hook)
    _wrap_rms(base.norm, "final", final=True)
    # ---- linear-layer read geometry (kernel entry at T = 1)
    f_rec = QM.torch_recurrent_gated_delta_rule

    def rec_kernel(query, key, value, *a, **kw):
        if FZ.mode is not None and query.shape[1] == 1:
            l = FZ.cur
            if FZ.mode == "rec":
                _put("rd", ("lin", l), (query, key, value, kw["g"], kw["beta"]))
            elif "rd" in FZ.on:
                q0, k0, v0, g0, b0 = _get("rd", ("lin", l))
                B = query.shape[0]
                query, key, value = (_bc(x, B).to(query.dtype) for x in (q0, k0, v0))
                kw = dict(kw)
                kw["g"], kw["beta"] = _bc(g0, B).to(kw["g"].dtype), _bc(b0, B).to(kw["beta"].dtype)
        return f_rec(query, key, value, *a, **kw)
    QM.torch_recurrent_gated_delta_rule = rec_kernel


def _wrap_rms(mod, key, final=False):
    f0 = mod.forward
    eps = mod.eps

    def fwd(x, mod=mod, f0=f0, key=key):
        if FZ.mode is None or x.shape[1] != 1:
            return f0(x)
        if final:
            FZ.hfin = x[:, -1].detach().clone()
        x32 = x.float()
        rstd = torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + mod.eps)
        if FZ.mode == "rec":
            _put("ln", key, rstd)
        elif "ln" in FZ.on:
            rstd = _bc(_get("ln", key), x.shape[0])
        out = x32 * rstd
        out = out * (1.0 + mod.weight.float())
        return out.type_as(x)
    mod.forward = fwd


if __name__ == "__main__":
    print("conds", {k: sorted(v) for k, v in COND.items()})
