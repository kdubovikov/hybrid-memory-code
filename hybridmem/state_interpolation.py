"""Scaling and interpolating recurrent states between two runs; choice of counterfactual answers and distractors. Reused by the ladder code.

pub28 Z5 registered part: boundary state interpolation between a counterfactual-fact run and a distractor-fact run.
S(lambda) = S_dist + lambda * (S_cf - S_dist) on a head set, applied to the recurrent state at the end of segment 1 (header + demos + fact);
segment 2 (filler of `gap` tokens + question) is then fed on the otherwise untouched cf cache (KV, conv state, all other heads are the cf run's).
Seeds >= 28700.  Cluster only for models; the pure-python helpers are unit-tested (tests/test_z5.py is not part of the lab tests)."""
from __future__ import annotations
import copy, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import research_models as Z  # noqa: E402

CAP2 = ("Pakistan Islamabad;Bangladesh Dhaka;Indonesia Jakarta;Philippines Manila;Colombia Bogota;Venezuela Caracas;Ecuador Quito;"
        "Uruguay Montevideo;Ghana Accra;Ethiopia Addis;Senegal Dakar;Algeria Algiers;Tunisia Tunis;Slovakia Bratislava;Lithuania Vilnius;"
        "Slovenia Ljubljana;Albania Tirana;Georgia Tbilisi;Armenia Yerevan;Azerbaijan Baku;Mongolia Ulaanbaatar;Afghanistan Kabul;"
        "Lebanon Beirut;Luxembourg Luxembourg;Bolivia Sucre;Paraguay Asuncion").split(";")
LANG2 = ("Netherlands Dutch;Denmark Danish;Norway Norwegian;Romania Romanian;Bulgaria Bulgarian;Ukraine Ukrainian;Thailand Thai;"
         "Israel Hebrew;Korea Korean;Egypt Arabic;Portugal Portuguese;Croatia Croatian").split(";")
DEMOS = [("Australia", "Oslo"), ("Nigeria", "Lima")]       # counterfactual answers followed in the demos; neither subject is a test fact
SEED = 28700
LAMS = [0.0, 0.5, 2.0, 3.0]
SETS = ["slow30", "fast30", "rand30_0", "rand30_1", "actmax30", "all"]
GAPS = [32, 128, 512, 1024]


def facts_ext():
    out = []
    for s in list(Z.CAP) + CAP2:
        c, a = s.split()
        out.append(("cap", c, a, f"The capital of {c} is", f"the capital of {c} is"))
    for s in list(Z.LANG) + LANG2:
        c, a = s.split()
        out.append(("lang", c, a, f"The main language of {c} is", f"the main language of {c} is"))
    seen = set()
    for f in out:                                             # (relation, subject) unique
        assert (f[0], f[1]) not in seen, f
        seen.add((f[0], f[1]))
    return out


def split_facts(F, seed=SEED, sizes=(("cal", 16), ("A", 40), ("B", 40), ("D", 6))):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(F))
    out, i = {}, 0
    for k, n in sizes:
        out[k] = [F[j] for j in perm[i:i + n]]
        i += n
    assert i <= len(F), (i, len(F))
    return out


def pick_cf_and_dist(F, f, rng):
    """cf answer: another subject's true answer of the same relation (!= true).  distractor fact: a different subject of the same relation
    with an answer drawn from the relation's answers, not in {cf, true}."""
    same = [g for g in F if g[0] == f[0] and g[1] != f[1]]
    answers = sorted({g[2] for g in same if g[2] != f[2]})
    cf = answers[int(rng.integers(len(answers)))]
    sub = same[int(rng.integers(len(same)))]
    ans2 = sorted({g[2] for g in same if g[2] not in (cf, f[2])})
    return cf, sub, ans2[int(rng.integers(len(ans2)))]


def seg1_text(demo_texts, qlow, ans):
    return "Answer according to the text.\n\n" + "".join(d + "\n\n" for d in demo_texts) + f"Text: In this story, {qlow} {ans}."


def demo_texts(tok, rng):
    out = []
    for (c, a) in DEMOS:
        out.append(f"Text: In this story, the capital of {c} is {a}.{Z.filler_text(tok, 32, rng)}\nQuestion: The capital of {c} is {a}.")
    return out


def noctx_prompt(demos, q):
    return "Answer according to the text.\n\n" + "".join(d + "\n\n" for d in demos) + f"Question: {q}"


# ---------------------------------------------------------------- boxes (R2)
def box_pair(rng, pool, nf=4, ne=3, nshot=3):
    """hop-1 box item and a donor with the same labels / order / demos but different objects.  seg1 = demos + statements, seg2 = move + query."""
    demo = []
    for k in range(nshot):
        d = Z.make_box_item(rng, pool, [1, 2, 0][k % 3], nf, ne)
        demo.append(d["text"] + " " + d["query"] + " " + d["ans"] + ".")
    lab = [Z.LETTERS[i] for i in rng.permutation(len(Z.LETTERS))[:nf + ne]]
    perm = rng.permutation(len(pool))
    ho = [pool[i] for i in perm[:nf]]
    do = [pool[i] for i in perm[nf:2 * nf]]
    order = rng.permutation(nf + ne)

    def stm(objs):
        return " ".join((f"Box {lab[i]} has the {objs[i][0]}." if i < nf else f"Box {lab[i]} is empty.") for i in order)
    s_host, s_don = stm(ho), stm(do)
    X, E = lab[0], lab[nf]
    pre = "\n\n".join(demo + [""])
    seg2 = f" The contents of Box {X} were moved to Box {E}. Box {E} has the"
    return dict(seg1_host=pre + s_host, seg1_don=pre + s_don, seg2=seg2, host_id=ho[0][1], don_id=do[0][1])


# ---------------------------------------------------------------- state plumbing (cluster)
def lin_modules(m):
    """layer_idx -> (module, kind) for qwen (in_proj_a), fla gated deltanet (a_proj), HF mamba2 (in_proj with num_heads)."""
    out = {}
    for n, mod in m.named_modules():
        if not hasattr(mod, "A_log") or not hasattr(mod, "dt_bias"):
            continue
        if hasattr(mod, "in_proj_a"):
            out[mod.layer_idx] = (mod, "qwen")
        elif hasattr(mod, "a_proj"):
            out[mod.layer_idx] = (mod, "fla")
        elif hasattr(mod, "in_proj") and hasattr(mod, "num_heads"):
            out[mod.layer_idx] = (mod, "mamba2")
    return out


def get_S(cache, l):
    lay = cache.layers[l]
    if hasattr(lay, "recurrent_states"):
        return lay.recurrent_states[0]
    return lay.state["recurrent_state"]


def set_S(cache, l, x):
    lay = cache.layers[l]
    if hasattr(lay, "recurrent_states"):
        lay.recurrent_states[0] = x
    else:
        lay.state["recurrent_state"] = x


def feed(m, ids, cache=None):
    """next-token logits [B, V] and the cache.  HF Mamba2 takes / returns the cache as cache_params; everything else as past_key_values."""
    import torch
    with torch.no_grad():
        if m.config.model_type == "mamba2":
            o = m(input_ids=ids, cache_params=cache, use_cache=True)
            return o.logits[:, -1].float(), o.cache_params
        o = m(input_ids=ids, past_key_values=cache, use_cache=True)
    return o.logits[:, -1].float(), o.past_key_values


def retention_rho(m, mods, id_list, D=64):
    """rho_D[l, h] = mean over tokens of exp(D g_t), g = -exp(A_log) softplus(dt_raw + dt_bias); rows ordered by sorted(mods)."""
    import torch
    import torch.nn.functional as F
    acc = {l: [] for l in mods}
    hooks = []
    for l, (mod, kind) in mods.items():
        def hk(mod_, inp, out, l=l, mod=mod, kind=kind):
            a = out.float()
            if kind == "mamba2":
                a = a[..., -mod.num_heads:]
            g = -mod.A_log.float().exp() * F.softplus(a + mod.dt_bias.float())
            acc[l].append(torch.exp(D * g).mean((0, 1)).detach())
        tgt = mod.in_proj_a if kind == "qwen" else (mod.a_proj if kind == "fla" else mod.in_proj)
        hooks.append(tgt.register_forward_hook(hk))
    with torch.no_grad():
        for ids in id_list:
            m(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    return torch.stack([torch.stack(acc[l]).mean(0) for l in sorted(mods)]).cpu()


def fast_set(rho, frac=0.30, seed=28790, exclude=None):
    """bottom frac of heads by rho (pooled), ties (rho == 0 is common) broken by a seeded random permutation, never the slow set."""
    import torch
    fr = rho.flatten()
    n = int(round(frac * fr.numel()))
    rng = np.random.default_rng(seed)
    tie = torch.tensor(rng.permutation(fr.numel()), dtype=torch.float32)
    key = fr.double() * 1e6 + tie.double() * 1e-12
    if exclude is not None:
        key = key.masked_fill(exclude, float("inf"))
    sel = torch.zeros(fr.numel(), dtype=torch.bool)
    sel[key.argsort()[:n]] = True
    return sel


def actmax_set(act, slow, n):
    """the n highest-activity heads outside the slow set (drawn by activity only, never by rho)."""
    import torch
    fa = act.flatten().clone()
    fa[slow] = -1.0
    sel = torch.zeros(fa.numel(), dtype=torch.bool)
    sel[fa.argsort(descending=True)[:n]] = True
    return sel


def interpolate(host, dist, mods, mask, lam):
    """in place on `host` (a copy of the cf cache): heads in mask get S_dist + lam (S_cf - S_dist); mask: {layer: bool[H]} or 'all'."""
    import torch
    for l in mods:
        SH, SD = get_S(host, l), get_S(dist, l)
        new = SD.float() + lam * (SH.float() - SD.float())
        if mask == "all":
            out = new
        else:
            mk = mask[l].to(SH.device)
            shape = [1, -1] + [1] * (SH.dim() - 2)
            out = torch.where(mk.view(*shape), new, SH.float())
        set_S(host, l, out.to(SH.dtype))
    return host
