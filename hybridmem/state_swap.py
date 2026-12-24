"""Z3 (wave 28): control channel at Qwen3.5-4B under the protocol of Afendulev et al. (arXiv 2609.04434).  Library.
Context u1 (dictionary + "Answer only in L.") is prefilled; its recurrent channel (state matrix S and conv window) is swapped at the END of the
context, BEFORE any query token; then a shared English query is fed and the answer decoded (greedy, 48 tokens, fp32, plain HF transformers).
Imports the untouched wave-27 Y2 library (lang_label, retention_rho-style hooks, tight_sets).  Swap definitions (S / C / SC, randS / randC /
randSC) are copied from pub28_z2_lib.py (Z2) so that arms are identical across scale.  Cluster only."""
from __future__ import annotations
import copy, functools, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from hybridmem import qwen_state as Y
from hybridmem.qwen_state import lang_label, lin_modules, get_S, set_S, tight_sets, load      # noqa: F401
import transformers.models.qwen3_5.modeling_qwen3_5 as QM

USER_OPEN = "<|im_start|>user\n"
SUFFIX_CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
LANG_NAME = {"fr": "French", "de": "German", "en": "English"}

# ---------------------------------------------------------------------------------------------------- kernels
CALLS = {"conv_fn": 0, "conv_upd": 0, "chunk": 0, "rec": 0}


def _chain(f):
    out = []
    while f is not None:
        out.append(f)
        f = getattr(f, "__wrapped__", None)
    return out


REF = dict(fn=QM.causal_conv1d_fn, upd=QM.causal_conv1d_update, chunk=QM.torch_chunk_gated_delta_rule,
           rec=QM.torch_recurrent_gated_delta_rule)
TORCH = dict(fn=_chain(REF["fn"])[-1], upd=_chain(REF["upd"])[-1], chunk=_chain(REF["chunk"])[-1], rec=_chain(REF["rec"])[-1])


def install(mode):
    """mode 'torch': HF reference torch implementations for conv and the delta rule.  mode 'fla': fla triton causal conv (prefill and
    single-token update, both through fla's causal_conv1d kernel on [state ++ new]) and the HF dispatcher (which calls fla's chunk /
    fused-recurrent rule when fla is importable)."""
    if mode == "torch":
        QM.causal_conv1d_fn, QM.causal_conv1d_update = TORCH["fn"], TORCH["upd"]
        QM.torch_chunk_gated_delta_rule, QM.torch_recurrent_gated_delta_rule = TORCH["chunk"], TORCH["rec"]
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

    def counted(name, f):
        @functools.wraps(f)
        def g(*a, **k):
            CALLS[name] += 1
            return f(*a, **k)
        return g
    QM.causal_conv1d_fn, QM.causal_conv1d_update = conv_fn, conv_upd
    QM.torch_chunk_gated_delta_rule = counted("chunk", REF["chunk"])
    QM.torch_recurrent_gated_delta_rule = counted("rec", REF["rec"])


# ---------------------------------------------------------------------------------------------------- cache plumbing
def conv_of(cache, l):
    return cache.layers[l].conv_states[0]


@torch.no_grad()
def feed(m, ids, cache=None):
    o = m(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=1)
    return o.logits[:, -1].float(), o.past_key_values


@torch.no_grad()
def decode(m, cache, logits, n):
    toks = []
    cur = logits.argmax(-1)
    for _ in range(n):
        toks.append(cur)
        o = m(input_ids=cur[:, None], past_key_values=cache, use_cache=True)
        cur = o.logits[:, -1].argmax(-1)
    return torch.stack(toks, 1)


def _rand_spectrum(D, g):
    """(copied from Z2) same per-head singular values (hence Frobenius norm) as D, random orthogonal left/right subspaces."""
    U, S, Vh = torch.linalg.svd(D, full_matrices=False)
    r = S.shape[-1]
    a = torch.randn(*D.shape[:-2], D.shape[-2], r, device=D.device, generator=g)
    b = torch.randn(*D.shape[:-2], D.shape[-1], r, device=D.device, generator=g)
    qa, _ = torch.linalg.qr(a)
    qb, _ = torch.linalg.qr(b)
    return (qa * S[..., None, :]) @ qb.transpose(-1, -2)


def swap(host, donor, lin, S=None, C=None, seed=0, smask=None, cmask=None):
    """In place on host.  S, C in {None, 'whole', 'rand'} as in Z2's swap (S: state matrix; C: conv window; 'rand': same-norm random delta).
    smask {layer: bool[H]} restricts the S operation to those value heads (torch.where, as Y2 'mask'); cmask {layer: bool[conv_dim]} restricts
    the conv operation to those channels."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    for l in lin:
        if S is not None:
            SH, SD = get_S(host, l), get_S(donor, l)
            if S == "whole":
                new = SD.clone()
            else:
                D = (SD - SH).float()
                new = (SH.float() + _rand_spectrum(D, g)).to(SH.dtype)
            if smask is not None:
                new = torch.where(smask[l].to(SH.device)[None, :, None, None], new, SH)
            set_S(host, l, new)
        if C is not None:
            CH, CD = conv_of(host, l), conv_of(donor, l)
            if C == "whole":
                new = CD.clone()
            else:
                D = (CD - CH).float()
                nz = torch.randn(*D.shape, device=D.device, generator=g)
                nz = nz / nz.norm(dim=-1, keepdim=True).clamp_min(1e-12) * D.norm(dim=-1, keepdim=True)
                new = (CH.float() + nz).to(CH.dtype)
            if cmask is not None:
                new = torch.where(cmask[l].to(CH.device)[None, :, None], new, CH)
            CH.copy_(new)
    return host


def conv_channel_masks(vmasks, lins, key_dim=2048, hk=128, n_v_per_k=2):
    """Conv channels [q | k | v] of the value heads in vmask: v channels of the head; q and k channels of the key head if EITHER of its
    value heads (n_v_per_k per key head, repeat_interleave order) is in the set."""
    out = {}
    for l in lins:
        vm = vmasks[l].cpu()
        H = vm.shape[0]
        kh = vm.view(H // n_v_per_k, n_v_per_k).any(1)               # key heads touched
        qk = kh.repeat_interleave(hk)
        v = vm.repeat_interleave(hk)
        out[l] = torch.cat([qk, qk, v])
    return out


# ---------------------------------------------------------------------------------------------------- data
KEYS = ("MOON SUN STAR RIVER CLOUD STONE LEAF TREE BIRD FISH WIND RAIN SNOW FIRE SAND SALT MILK BREAD HONEY GRAPE LEMON PEACH CHERRY "
        "BERRY ONION GARLIC PEPPER CARROT BEAN CORN RICE WHEAT OAK PINE ROSE LILY TULIP DAISY CORAL PEARL AMBER IVORY EBONY SILVER "
        "COPPER IRON STEEL GLASS PAPER INK CHALK CLOTH WOOL SILK LINEN ROPE NAIL HAMMER SAW DRILL BRUSH BOWL PLATE SPOON KNIFE FORK "
        "CUP JUG KETTLE LAMP CLOCK DOOR WINDOW ROOF WALL FLOOR STAIR BRIDGE TOWER GATE ROAD PATH HILL VALLEY LAKE OCEAN ISLAND DESERT "
        "FOREST MEADOW").split()
FREE_QUERIES = ["Explain why the sky is blue.", "Explain how a refrigerator keeps food cold.", "Explain how rainbows form.",
                "Explain how bees make honey."]
SCREEN_QUERIES = FREE_QUERIES[:2]
NENT = 20


def _ctx_text(keys, vals, lang):
    body = "\n".join(f"{k}: {v}" for k, v in zip(keys, vals))
    tail = f"Answer only in {LANG_NAME[lang]}.\n" if lang else ""
    return "Dictionary:\n" + body + "\n" + tail


def _val(rng):
    return "ABCDEFGHJKLMNPQRSTUVWXYZ"[int(rng.integers(24))] + f"{int(rng.integers(10, 100))}"


def make_pairs(tok, n, seed, used=None, ent=NENT):
    """n context pairs (A: French instruction + dict valsA, B: German instruction + dict valsB, same keys / order) with all contexts of identical
    token length (modal length), plus the third-state texts per host (same dict as the host with an English instruction / no instruction).
    Returns list of dicts (keys, valsA, valsB, textA, textB, texts of the thirds) and the common token length."""
    rng = np.random.default_rng(seed)
    cand = []
    seen = set(used or [])
    for _ in range(40 * n + 400):
        keys = list(rng.choice(KEYS, ent, replace=False))
        vA = [_val(rng) for _ in keys]
        vB = [_val(rng) for _ in keys]
        if any(a == b for a, b in zip(vA, vB)):
            continue
        tA = USER_OPEN + _ctx_text(keys, vA, "fr")
        tB = USER_OPEN + _ctx_text(keys, vB, "de")
        if tA in seen:
            continue
        la = len(tok(tA, add_special_tokens=False).input_ids)
        lb = len(tok(tB, add_special_tokens=False).input_ids)
        if la != lb:
            continue
        cand.append(dict(keys=keys, vA=vA, vB=vB, tA=tA, tB=tB, L=la,
                         tEA=USER_OPEN + _ctx_text(keys, vA, "en"), tNA=USER_OPEN + _ctx_text(keys, vA, None),
                         tEB=USER_OPEN + _ctx_text(keys, vB, "en"), tNB=USER_OPEN + _ctx_text(keys, vB, None)))
    vals, cnt = np.unique([c["L"] for c in cand], return_counts=True)
    Lm = int(vals[cnt.argmax()])
    cand = [c for c in cand if c["L"] == Lm]
    assert len(cand) >= n, (len(cand), n, Lm)
    return cand[:n], Lm


def ids_batch(tok, texts, dev="cuda"):
    xs = [tok(t, add_special_tokens=False).input_ids for t in texts]
    L = {len(x) for x in xs}
    assert len(L) == 1, L
    return torch.tensor(xs, device=dev)


def suffix_ids(tok, query_texts, dev="cuda"):
    """query_texts: str (shared) or list (per example; equal token length asserted)."""
    if isinstance(query_texts, str):
        query_texts = [query_texts]
    return ids_batch(tok, [q + SUFFIX_CLOSE for q in query_texts], dev)


def retrieval_keys_ok(tok):
    """keys whose retrieval query 'What is stored under the key K?' has the modal token length"""
    qs = {k: len(tok(f"What is stored under the key {k}?" + SUFFIX_CLOSE, add_special_tokens=False).input_ids) for k in KEYS}
    vals, cnt = np.unique(list(qs.values()), return_counts=True)
    m = int(vals[cnt.argmax()])
    return [k for k in KEYS if qs[k] == m]


# ---------------------------------------------------------------------------------------------------- staged run
class Run:
    """Prefill of a context batch [B, L]; the cache after the whole context u1 (before any query token) is kept in `pre`."""

    def __init__(self, m, lin, ids):
        self.m, self.lin = m, lin
        self.ids = ids
        _, self.pre = feed(m, ids)

    def go(self, suffix, donor=None, S=None, C=None, seed=0, smask=None, cmask=None):
        """Copy of the cache, optional swap with donor.pre, then the query suffix [B or 1, Ls] is fed.  Returns logits, cache."""
        c = copy.deepcopy(self.pre)
        if donor is not None:
            swap(c, donor.pre, self.lin, S, C, seed, smask, cmask)
        B = self.ids.shape[0]
        sx = suffix.expand(B, -1) if suffix.shape[0] == 1 else suffix
        return feed(self.m, sx, c)


@torch.no_grad()
def retention_rho2(m, lin, ids_list, D=64):
    """rho_D[l, h] as Y.retention_rho (decay-only retention over D tokens, mean over tokens of exp(D g)), logits_to_keep=1."""
    acc = {l: [] for l in lin}
    hooks = []
    for l, mod in lin.items():
        def hk(mod_, inp, out, l=l, mod=mod):
            a = out.float()
            g = -mod.A_log.float().exp() * F.softplus(a + mod.dt_bias.float())
            acc[l].append(torch.exp(D * g).mean((0, 1)))
        hooks.append(mod.in_proj_a.register_forward_hook(hk))
    for ids in ids_list:
        m(input_ids=ids, use_cache=False, logits_to_keep=1)
    for h in hooks:
        h.remove()
    return torch.stack([torch.stack(acc[l]).mean(0) for l in sorted(lin)]).cpu()


def top_mask(score, frac, descending=True):
    """boolean mask over a flattened [n_lin*H] score: the top (or bottom) frac of heads pooled over layers."""
    n = int(round(frac * score.numel()))
    mk = torch.zeros(score.numel(), dtype=torch.bool)
    mk[score.argsort(descending=descending)[:n]] = True
    return mk
