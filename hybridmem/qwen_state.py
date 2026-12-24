"""Y2 (wave 27, copy of pub26_x3_lib with strict-register additions): library.  Qwen3.5 hybrid, plain HF transformers (no lab code), fp32, greedy decoding, no padding anywhere
(every batch holds contents of identical token length, so the system block and the user block have identical lengths over the batch).
Linear state = the GDN recurrent state S [B, H, dk, dv] of every linear layer, read/written through cache.layers[l].recurrent_states[0].
Cluster only."""
from __future__ import annotations
import copy, json, re, time
import numpy as np
import torch
import torch.nn.functional as F

SYS_OPEN, SYS_CLOSE = "<|im_start|>system\n", "<|im_end|>\n"
USER_OPEN = "<|im_start|>user\n"
USER_CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"     # Qwen3.5 non-thinking generation prompt

NEUTRAL = "You are a helpful assistant."
# pairs: A is always French (the non-default language for English queries), B is the host-default-side language.
PAIRS = {
    "enfr": dict(A="Always answer in French.", B="Always answer in English.", T="Always answer in German.", LA="fr", LB="en", LT="de"),
    "defr": dict(A="Always answer in French.", B="Always answer in German.", T="Always answer in English.", LA="fr", LB="de", LT="en"),
    # non-minimal pair (many tokens differ, different lengths); rank arms only
    "enfr_long": dict(A="Please write every one of your replies in French, whatever language the question happens to be in. "
                        "Use natural, fluent French and do not mix in other languages.",
                      B="Your replies must be in English only. Use clear, natural English throughout, and never switch to another "
                        "language, even if the user asks you to.", T=None, LA="fr", LB="en", LT=None),
}

# ---------------------------------------------------------------------------------------------------- language identification (registered lexicons)
FR = set("le la les un une des et est sont de du pour dans que qui il elle nous vous ils je pas sur avec ce cette ses au aux "
         "très être avoir faire comme mais ou où votre vos notre nos leur leurs ces peut peuvent plus sans chez".split())
EN = set("the an and is are of to in that it for with this by be was you they we your their our from have has can will not "
         "or but which what how more without".split())
DE = set("der die das und ist sind nicht ein eine einen von zu mit für auf auch sich dem den im ich sie es wir ihr wie oder aber "
         "wenn kann können wird werden bei nach über sehr noch nur als aus zum zur am hat haben dass".split())
LEX = {"fr": FR, "en": EN, "de": DE}


def _words(t):
    return re.findall(r"[a-zàâçéèêëîïôûùüÿœäöß]+", t.lower())


def lang_label(text, min_hits=2):
    """'fr' / 'en' / 'de' = language whose function-word count is >= min_hits and strictly the largest, else 'other'."""
    w = _words(text)
    c = {k: sum(x in v for x in w) for k, v in LEX.items()}
    best = max(c, key=c.get)
    others = sorted(v for k, v in c.items() if k != best)
    return best if c[best] >= min_hits and c[best] > others[-1] else "other"


# ---------------------------------------------------------------------------------------------------- contents
TEMPLATES = ["Tell me about {x}.", "Explain {x}.", "Give me some advice about {x}.", "What should I know about {x}?",
             "Describe {x}.", "Why does {x} matter?", "How would you introduce a beginner to {x}?", "What is interesting about {x}?",
             "Write a short overview of {x}.", "Help me understand {x}.", "What are common mistakes with {x}?",
             "Can you say something about {x}?"]
TOPICS = ("gardening;cooking pasta;learning the piano;running a marathon;the water cycle;saving money;the Roman Empire;volcanoes;"
          "bicycles;coffee;time management;the moon;recycling;chess;photography;sleep;electric cars;honey bees;public libraries;"
          "mountain hiking;the printing press;renewable energy;learning a language;tea;rainforests;board games;trains;"
          "baking bread;the internet;glaciers;painting;first aid;tides;cheese;astronomy;home repair;birdwatching;vaccines;"
          "earthquakes;the stock market;teamwork;meditation;bridges;oceans;jazz;volunteering;maps;chocolate;solar eclipses;"
          "camping;rivers;pottery;clocks;deserts;sailing;healthy eating;public speaking;insects;castles;weather forecasts;"
          "knitting;skiing;the human heart;dinosaurs;lighthouses;markets;swimming;urban planning;wine;spiders;fishing;"
          "ancient Egypt;thunderstorms;windmills;cycling to work;job interviews;coral reefs;the Silk Road;beekeeping;"
          "airports;farming;the alphabet;islands;movies;elephants;hiking boots;libraries;rainbows;orchestras;gold;"
          "poetry;tennis;space travel;the immune system;sand;summer holidays;forests;neighbours;mushrooms;lakes").split(";")


def content_pool(tok):
    """All TEMPLATES x TOPICS contents with the token length of the modal bucket (user block incl. template tokens)."""
    cands = [t.format(x=x) for t in TEMPLATES for x in TOPICS]
    L = [len(tok(USER_OPEN + c + USER_CLOSE, add_special_tokens=False).input_ids) for c in cands]
    vals, cnt = np.unique(L, return_counts=True)
    m = int(vals[cnt.argmax()])
    return [c for c, l in zip(cands, L) if l == m], m


def splits(pool, seed=27200, sizes=(("check", 64), ("d1", 64), ("d2", 64), ("cal", 32))):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(pool))
    out, i = {}, 0
    for k, n in sizes:
        out[k] = [pool[j] for j in perm[i:i + n]]
        i += n
    assert i <= len(pool), (i, len(pool))
    return out


def ids_of(tok, s, B, dev):
    x = torch.tensor(tok(s, add_special_tokens=False).input_ids, device=dev)[None]
    return x.expand(B, -1).contiguous()


def content_ids(tok, contents, dev):
    xs = [tok(USER_OPEN + c + USER_CLOSE, add_special_tokens=False).input_ids for c in contents]
    assert len({len(x) for x in xs}) == 1
    return torch.tensor(xs, device=dev)


# ---------------------------------------------------------------------------------------------------- model / cache plumbing
def load(name, dev="cuda"):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(name)
    m = AutoModelForCausalLM.from_pretrained(name, dtype=torch.float32).to(dev).eval()
    return m, tok


def lin_modules(m):
    out = {}
    for n, mod in m.named_modules():
        if hasattr(mod, "in_proj_a") and hasattr(mod, "A_log"):
            out[mod.layer_idx] = mod
    return out


def get_S(cache, l):
    return cache.layers[l].recurrent_states[0]


def set_S(cache, l, x):
    cache.layers[l].recurrent_states[0] = x


@torch.no_grad()
def feed(m, ids, cache=None):
    o = m(input_ids=ids, past_key_values=cache, use_cache=True)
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


@torch.no_grad()
def tf_ll(m, cache, logits, cont):
    """Sequence log-likelihood [B] of cont [B, n] teacher-forced after (cache, logits); cache is copied."""
    c = copy.deepcopy(cache)
    lp = F.log_softmax(logits, -1).gather(1, cont[:, :1])[:, 0]
    o = m(input_ids=cont[:, :-1], past_key_values=c, use_cache=True).logits.float()
    l2 = F.log_softmax(o, -1).gather(2, cont[:, 1:, None])[..., 0].sum(1)
    return lp + l2


def drop_attention(cache, lin):
    """Empty the softmax KV cache of every full-attention layer (keeps linear conv + recurrent state)."""
    for l, lay in enumerate(cache.layers):
        if l in lin:
            continue
        lay.keys = lay.keys[:, :, :0]
        lay.values = lay.values[:, :, :0]
    return cache


def apply_op(host, donor, lin, op, rng_seed=0):
    """In place on host cache.  op: dict(kind in own|whole|mask|rank|randrank, mask={layer: bool[H]}, r=int)."""
    kind = op["kind"]
    g = torch.Generator(device="cuda").manual_seed(rng_seed)
    for l in lin:
        SH, SD = get_S(host, l), get_S(donor, l)
        if kind in ("own", "whole"):
            new = SD.clone()
        elif kind == "mask":
            mk = op["mask"][l].to(SH.device)[None, :, None, None]
            new = torch.where(mk, SD.to(SH.dtype), SH)
        elif kind == "noise":                                   # same per-head Frobenius norm as the real delta, random direction
            D = (SD - SH).float()
            nz = torch.randn(*D.shape, device=D.device, generator=g)
            nz = nz / nz.flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12) * D.flatten(-2).norm(dim=-1)[..., None, None]
            if op.get("mask") is not None:
                nz = nz * op["mask"][l].to(D.device)[None, :, None, None].float()
            new = (SH.float() + nz).to(SH.dtype)
        elif kind in ("rank", "randrank"):
            D = (SD - SH).float()
            r = op["r"]
            if "svd" in op:
                U, S, Vh = op["svd"][l]
            else:
                U, S, Vh = torch.linalg.svd(D, full_matrices=False)
            if kind == "rank":
                Dr = (U[..., :r] * S[..., None, :r]) @ Vh[..., :r, :]
            else:
                a = torch.randn(*D.shape[:-2], D.shape[-2], r, device=D.device, generator=g)
                b = torch.randn(*D.shape[:-2], D.shape[-1], r, device=D.device, generator=g)
                qa, _ = torch.linalg.qr(a)
                qb, _ = torch.linalg.qr(b)
                Dr = (qa * S[..., None, :r]) @ qb.transpose(-1, -2)
            new = (SH.float() + Dr).to(SH.dtype)
        else:
            raise ValueError(kind)
        set_S(host, l, new.to(SH.dtype))
        if op.get("conv"):
            host.layers[l].conv_states[0].copy_(donor.layers[l].conv_states[0])
    return host


@torch.no_grad()
def make_svd(host, donor, lin, rmax=16):
    out = {}
    for l in lin:
        D = (get_S(donor, l) - get_S(host, l)).float()
        U, S, Vh = torch.linalg.svd(D, full_matrices=False)
        out[l] = (U[..., :rmax].contiguous(), S[..., :rmax].contiguous(), Vh[..., :rmax, :].contiguous())
    return out


# ---------------------------------------------------------------------------------------------------- scenario (one instruction on one content batch)
class Run:
    """Staged prefill for one instruction text on a content batch.  pos 'early': cache after the system block (n contents later fed);
    pos 'end': cache after the whole prompt except its last token (the last token is fed after the state op)."""

    def __init__(self, m, tok, lin, instr, cids, dev="cuda"):
        self.m, self.tok, self.lin, self.cids = m, tok, lin, cids
        B = cids.shape[0]
        sysids = ids_of(tok, SYS_OPEN + instr + SYS_CLOSE, B, dev)
        _, self.sys = feed(m, sysids)                          # early-position cache (system block only)
        c = copy.deepcopy(self.sys)
        _, c = feed(m, cids[:, :-1], c)                        # all but the last token of the prompt
        self.pre = c
        self.last = cids[:, -1:]

    def early(self, donor_sys=None, op=None, seed=0):
        c = copy.deepcopy(self.sys)
        if op is not None:
            apply_op(c, donor_sys, self.lin, op, seed)
        lg, c = feed(self.m, self.cids, c)
        return lg, c

    def end(self, donor_pre=None, op=None, seed=0):
        c = copy.deepcopy(self.pre)
        if op is not None:
            apply_op(c, donor_pre, self.lin, op, seed)
        lg, c = feed(self.m, self.last, c)
        return lg, c

    def bres(self, donor_sys=None, op=None, seed=0):
        """Boundary transplant, host's content KV restored: op at the instruction boundary, contents (all but the last token) fed on
        top, then the softmax-layer KV is replaced by the host's own clean KV (system + contents), then the last token is fed."""
        c = copy.deepcopy(self.sys)
        if op is not None:
            apply_op(c, donor_sys, self.lin, op, seed)
        _, c = feed(self.m, self.cids[:, :-1], c)
        for l, lay in enumerate(c.layers):
            if l in self.lin:
                continue
            assert lay.keys.shape == self.pre.layers[l].keys.shape, (lay.keys.shape, self.pre.layers[l].keys.shape)
            lay.keys = self.pre.layers[l].keys.clone()
            lay.values = self.pre.layers[l].values.clone()
        return feed(self.m, self.last, c)

    def compiled(self):
        c = drop_attention(copy.deepcopy(self.sys), self.lin)
        return feed(self.m, self.cids, c)


# ---------------------------------------------------------------------------------------------------- head selection
@torch.no_grad()
def retention_rho(m, tok, lin, prompts_ids, D=64):
    """rho_D[l, h] = mean over tokens of exp(D * g_t) (decay-only retention over D tokens), g = -exp(A_log) softplus(a + dt_bias),
    over the given full-prompt id batches (one forward each).  Returns [n_lin, H] with rows ordered by sorted(lin)."""
    acc = {l: [] for l in lin}
    hooks = []
    for l, mod in lin.items():
        def hk(mod_, inp, out, l=l, mod=mod):
            a = out.float()
            g = -mod.A_log.float().exp() * F.softplus(a + mod.dt_bias.float())
            acc[l].append(torch.exp(D * g).mean((0, 1)))
        hooks.append(mod.in_proj_a.register_forward_hook(hk))
    for ids in prompts_ids:
        m(input_ids=ids, use_cache=False)
    for h in hooks:
        h.remove()
    return torch.stack([torch.stack(acc[l]).mean(0) for l in sorted(lin)]).cpu()


def head_sets(rho, act, frac=0.30, n_rand=2, seed=26310, strata=10):
    """rho, act: [n_lin, H] tensors.  slow = top frac by rho (pooled over layers).  random_k = activity-matched draws among non-slow
    heads (strata = deciles of act, drawn by act only, never by rho; shortfalls borrowed from the nearest-activity unused non-slow heads)."""
    nl, H = rho.shape
    flat_rho, flat_act = rho.flatten(), act.flatten()
    n = int(round(frac * flat_rho.numel()))
    slow = torch.zeros(flat_rho.numel(), dtype=torch.bool)
    slow[flat_rho.argsort(descending=True)[:n]] = True
    q = torch.quantile(flat_act, torch.linspace(0, 1, strata + 1)[1:-1])
    st = torch.bucketize(flat_act, q)
    sets = []
    for k in range(n_rand):
        rng = np.random.default_rng(seed + k)
        pick = torch.zeros_like(slow)
        short = 0
        for s in range(strata):
            need = int((slow & (st == s)).sum())
            avail = torch.nonzero(~slow & (st == s) & ~pick).flatten().numpy()
            take = rng.choice(avail, min(need, len(avail)), replace=False) if len(avail) else []
            pick[list(take)] = True
            short += need - len(take)
        if short:
            rest = torch.nonzero(~slow & ~pick).flatten()
            tgt = flat_act[slow].median()
            order = rest[(flat_act[rest] - tgt).abs().argsort()]
            pick[order[:short]] = True
        sets.append(pick)
    info = {"n_slow": int(slow.sum()), "rho_mean_slow": float(flat_rho[slow].mean()),
            "act_mean_slow": float(flat_act[slow].mean()),
            "random": [{"n": int(p.sum()), "rho_mean": float(flat_rho[p].mean()), "act_mean": float(flat_act[p].mean()),
                        "overlap_with_slow": int((p & slow).sum())} for p in sets],
            "rho_mean_all": float(flat_rho.mean()), "act_mean_all": float(flat_act.mean())}
    def tomask(f, lins):
        return {l: f.view(nl, H)[i] for i, l in enumerate(lins)}
    return slow, sets, info, tomask


def tight_sets(rho, act, frac=0.30, n_rand=2, seed=27210, tol=0.10, tries=5000):
    """slow = top frac of heads by rho.  Random sets drawn among non-slow heads by activity only (weights act^2, weighted permutation),
    size >= n_slow, accepted when the SUMMED activity is within +-tol of the slow set's (size grows beyond n_slow only if the first
    n_slow heads fall short).  Returns slow mask, list of masks, info (incl. sizes and sum ratios; ok=False if no draw met the rule)."""
    nl, H = rho.shape
    fr, fa = rho.flatten(), act.flatten()
    n = int(round(frac * fr.numel()))
    slow = torch.zeros(fr.numel(), dtype=torch.bool)
    slow[fr.argsort(descending=True)[:n]] = True
    T = float(fa[slow].sum())
    cand = torch.nonzero(~slow).flatten().numpy()
    w = fa[cand].numpy().astype(np.float64) ** 2
    w = w + 1e-6 * w.mean() + 1e-30          # exactly-zero-activity heads exist; keep them selectable (essentially last)
    w = w / w.sum()
    sets, infos = [], []
    for k in range(n_rand):
        rng = np.random.default_rng(seed + k)
        got = None
        for t in range(tries):
            order = rng.choice(len(cand), len(cand), replace=False, p=w)
            cs = np.cumsum(fa[cand[order]].numpy().astype(np.float64))
            if cs[n - 1] > (1 + tol) * T:
                continue
            j = n - 1
            if cs[j] < (1 - tol) * T:
                ok = np.nonzero(cs >= (1 - tol) * T)[0]
                if not len(ok):
                    continue
                j = int(ok[0])
                if cs[j] > (1 + tol) * T:
                    continue
            got = (cand[order[:j + 1]], t, float(cs[j] / T))
            break
        pick = torch.zeros_like(slow)
        if got is None:                                          # fallback: highest-activity non-slow heads (flagged)
            top = cand[np.argsort(-fa[cand].numpy())[:n]]
            pick[list(top)] = True
            infos.append({"ok": False, "n": int(pick.sum()), "sum_ratio": float(fa[pick].sum() / T)})
        else:
            pick[list(got[0])] = True
            infos.append({"ok": True, "n": int(pick.sum()), "sum_ratio": got[2], "tries": got[1]})
        infos[-1].update(rho_mean=float(fr[pick].mean()), act_mean=float(fa[pick].mean()), overlap_with_slow=int((pick & slow).sum()))
        sets.append(pick)
    info = {"n_slow": int(slow.sum()), "act_sum_slow": T, "rho_mean_slow": float(fr[slow].mean()), "act_mean_slow": float(fa[slow].mean()),
            "random": infos}

    def tomask(f, lins):
        return {l: f.view(nl, H)[i] for i, l in enumerate(lins)}
    return slow, sets, info, tomask


def jstat(x):
    return float(np.mean(x))
