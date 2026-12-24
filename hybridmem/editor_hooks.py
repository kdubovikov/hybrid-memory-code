"""ZB1 (wave 29): editor grid at Qwen3.5-4B.  Library (cluster only; plain HF transformers, fla kernels, fp32, no TF32).
Reuses Z3's loading / kernels / cache plumbing (hybridmem.state_swap) and the frozen Y2 language labeller.

Pieces
  * kernels + q-capture hooks (first query position's unit read vector of every linear layer);
  * `Delta`: all state edits as functions of the donor-host difference D (per layer, [B,H,K,V]): SVD rank r, read-direction projection,
    donor-free mean difference, Frobenius-matched and READ-MATCHED random controls;
  * `LangEng`: language instruction task on the shared natural contexts / queries.  Contexts are left-padded (exact for the recurrent
    layers because padded hidden states are zeroed; attention masks pads), queries are bucketed by token length (no padding inside the query
    chunk, which would not be exact), and many arms are stacked in the batch dimension (rows = context x arm x query);
  * recall-key task (E4's target: "Facts: N lives in C ... Where does N live?" / "I know that N lives in **") with the key's attention
    entries kept or masked (custom float mask passed as {"full_attention": M, "linear_attention": None})."""
from __future__ import annotations
from hybridmem import paths
import ast, copy, json, sys
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
from hybridmem import state_swap as Z                       # noqa: E402
from hybridmem.state_swap import USER_OPEN, SUFFIX_CLOSE, lang_label  # noqa: E402,F401
QM = Z.QM
SHARED = paths.DATA / "shared_prompts"
NW = 48

# ------------------------------------------------------------------------------------------------------------------ kernels + capture
CAP = {"on": False, "which": "chunk", "q": []}


def install(mode="fla"):
    Z.install(mode)
    for nm, attr in (("chunk", "torch_chunk_gated_delta_rule"), ("rec", "torch_recurrent_gated_delta_rule")):
        f = getattr(QM, attr)

        def g(query, *a, __f=f, __nm=nm, **k):
            if CAP["on"] and CAP["which"] == __nm:
                CAP["q"].append(F.normalize(query[:, 0].float(), dim=-1).clone())      # [B,H,K] unit read vector at the first position of the chunk
            return __f(query, *a, **k)
        setattr(QM, attr, g)


class capture:
    def __init__(self, which): self.which = which
    def __enter__(self):
        CAP["on"], CAP["which"], CAP["q"] = True, self.which, []
        return CAP
    def __exit__(self, *a):
        CAP["on"] = False


# ------------------------------------------------------------------------------------------------------------------ cache plumbing
def expand_cache(cache, R):
    """repeat_interleave every row of the cache R times (recurrent / conv states and attention keys/values)."""
    for L in cache.layers:
        if hasattr(L, "recurrent_states"):
            for d in (L.conv_states, L.recurrent_states):
                for k, v in list(d.items()):
                    if v is not None:
                        d[k] = v.repeat_interleave(R, 0)
        kk = getattr(L, "keys", None)
        if kk is not None and torch.is_tensor(kk) and kk.numel() > 0:
            L.keys = L.keys.repeat_interleave(R, 0)
            L.values = L.values.repeat_interleave(R, 0)
    return cache


@torch.no_grad()
def feed(m, ids, cache=None, mask=None, keep=1):
    kw = {} if mask is None else {"attention_mask": mask}
    o = m(input_ids=ids, past_key_values=cache, use_cache=True, logits_to_keep=keep, **kw)
    return o.logits[:, -1].float(), o.past_key_values


@torch.no_grad()
def decode(m, cache, logits, n, mask=None, eos=None):
    toks = []
    cur = logits.argmax(-1)
    done = torch.zeros_like(cur, dtype=torch.bool)
    for _ in range(n):
        toks.append(cur)
        if eos is not None:
            done |= cur == eos
            if bool(done.all()):
                break
        kw = {}
        if mask is not None:
            mask = torch.cat([mask, torch.ones(mask.shape[0], 1, device=mask.device, dtype=mask.dtype)], 1)
            kw["attention_mask"] = mask
        o = m(input_ids=cur[:, None], past_key_values=cache, use_cache=True, **kw)
        cur = o.logits[:, -1].argmax(-1)
    out = torch.stack(toks, 1)
    if out.shape[1] < n:                                                         # pad with eos after early stop
        out = torch.cat([out, torch.full((out.shape[0], n - out.shape[1]), eos, device=out.device, dtype=out.dtype)], 1)
    return out


# ------------------------------------------------------------------------------------------------------------------ deltas
class Delta:
    """State edits built from the donor-host difference.  D[l]: [B,H,K,V]; qhat[l]: [B,Q,H,K] (unit read vectors at the read position);
    M[l]: [B|1,H,K,V] donor-free mean difference (per row or shared).  `delta(spec, l)` -> tensor broadcastable to [B,Q,H,K,V] (scale included, head mask NOT applied).
    spec: dict(kind in diff | readproj | rand_fro | rand_read, src in pair | mean, r int or None (full), scale float, seed int)."""

    def __init__(self, D, qhat=None, M=None, fast_r1=False):
        self.D, self.q, self.M = D, qhat, M
        self._svd, self._msvd = {}, {}
        self.fast_r1 = fast_r1                       # rank 1 of the pair difference by batched power iteration instead of a full SVD (recall job, Addendum 4)

    @staticmethod
    def rank1_power(X, iters=14, seed=7):
        g = torch.Generator(device=X.device).manual_seed(seed)
        v = torch.randn(*X.shape[:-2], X.shape[-1], device=X.device, generator=g)
        v = v / v.norm(dim=-1, keepdim=True)
        for _ in range(iters):
            u = torch.einsum("...kv,...v->...k", X, v)
            u = u / u.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            v = torch.einsum("...kv,...k->...v", X, u)
            sg = v.norm(dim=-1, keepdim=True).clamp_min(1e-30)
            v = v / sg
        return sg[..., None] * u[..., :, None] * v[..., None, :]

    # -- bases
    def _svd_of(self, X):
        sh = X.shape
        U, S, Vh = torch.linalg.svd(X.reshape(-1, sh[-2], sh[-1]), full_matrices=False)
        return U.view(*sh[:-2], *U.shape[-2:]), S.view(*sh[:-2], S.shape[-1]), Vh.view(*sh[:-2], *Vh.shape[-2:])

    def factors(self, l, src):
        c = self._svd if src == "pair" else self._msvd
        if l not in c:
            c[l] = self._svd_of(self.D[l] if src == "pair" else self.M[l])
        return c[l]

    def base(self, l, src, r):
        X = (self.D if src == "pair" else self.M)[l]                      # [B|1,H,K,V]
        if r is None:
            return X
        if r == 1 and self.fast_r1 and src == "pair":
            return self.rank1_power(X)
        U, S, Vh = self.factors(l, src)
        return (U[..., :r] * S[..., None, :r]) @ Vh[..., :r, :]

    def read(self, X, l):
        """[B|1,H,K,V] matrix -> its read at qhat: [B,Q,H,V]."""
        return torch.einsum("bqhk,bhkv->bqhv", self.q[l], X.expand(self.q[l].shape[0], -1, -1, -1))

    # -- edits
    def delta(self, spec, l):
        kind, src, r, sc = spec["kind"], spec.get("src", "pair"), spec.get("r"), spec.get("scale", 1.0)
        if kind == "diff":
            return (sc * self.base(l, src, r))[:, None]
        if kind == "readproj":
            X = self.base(l, src, None)
            X = X.expand(self.q[l].shape[0], -1, -1, -1)
            w = torch.einsum("bqhk,bhkv->bqhv", self.q[l], X)
            return sc * torch.einsum("bqhk,bqhv->bqhkv", self.q[l], w)
        if kind in ("rand_fro", "rand_read"):
            T = self.base(l, src, r)                                            # the matrix this control stands in for
            g = torch.Generator(device=T.device).manual_seed(int(spec.get("seed", 0)) * 1009 + int(l))
            Bq, H, K, V = T.shape
            rr = K if r is None else r
            A = torch.randn(Bq, H, K, rr, device=T.device, generator=g)
            Bm = torch.randn(Bq, H, V, rr, device=T.device, generator=g)
            D0 = A @ Bm.transpose(-1, -2)
            D0 = D0 / D0.flatten(2).norm(dim=-1).clamp_min(1e-12)[..., None, None]
            if kind == "rand_fro":
                fro = T.flatten(2).norm(dim=-1)[..., None, None]
                return (sc * fro * D0)[:, None]
            t = self.read(T, l).norm(dim=-1)                                   # [B,Q,H]
            n0 = self.read(D0, l).norm(dim=-1).clamp_min(1e-12)
            return sc * (t / n0)[..., None, None] * D0[:, None]
        raise ValueError(kind)


# ------------------------------------------------------------------------------------------------------------------ head sets (as Z3)
def head_sets(m, tok, lin):
    """Z3's calibration (seed 28330, 32 dictionary pairs, decay-only retention rho(64)) -> `slow20` = top 20 % of the 768 heads by rho.
    Returns (SM20 {layer: bool[H] cpu}, info)."""
    LS = sorted(lin)
    H = next(iter(lin.values())).num_v_heads
    pairs, Lc = Z.make_pairs(tok, 32, 28330)
    cA = Z.ids_batch(tok, [p["tA"] for p in pairs])
    cB = Z.ids_batch(tok, [p["tB"] for p in pairs])
    suf0 = Z.suffix_ids(tok, Z.FREE_QUERIES[0])
    rho = Z.retention_rho2(m, lin, [torch.cat([cx, suf0.expand(cx.shape[0], -1)], 1) for cx in (cA, cB)])
    s20 = Z.top_mask(rho.flatten(), 0.20).view(len(LS), H)
    SM = {l: s20[i] for i, l in enumerate(LS)}
    info = {"n_slow20": int(s20.sum()), "per_layer": [int(s20[i].sum()) for i in range(len(LS))], "layers": LS, "H": H, "L_cal": Lc,
            "rho_slow20_mean": float(rho.flatten()[s20.flatten()].mean())}
    return SM, info


# ------------------------------------------------------------------------------------------------------------------ language data
def load_shared():
    q = json.load(open(SHARED / "queries.json"))["queries"]
    c = json.load(open(SHARED / "contexts.json"))["contexts"]
    ins = json.load(open(SHARED / "instructions.json"))["instructions"]["language"]
    return q, c, ins


def ctx_text(instr, ctx):
    return USER_OPEN + (instr + "\n\n" if instr else "") + ctx["text"].strip() + "\n\n"


def query_buckets(tok, qs, dev="cuda"):
    """group queries by token length (incl. the assistant suffix): list of (idx list, ids [nq, Lq])."""
    enc = [tok(q["text"] + SUFFIX_CLOSE, add_special_tokens=False).input_ids for q in qs]
    out = {}
    for i, x in enumerate(enc):
        out.setdefault(len(x), []).append(i)
    return [(idx, torch.tensor([enc[i] for i in idx], device=dev)) for _, idx in sorted(out.items())]


LANG_CODE = {"fr": 0, "de": 1, "en": 2, "other": 3}


class LangEng:
    ROWS_MAX = 240

    def __init__(self, m, tok, lin, SM):
        self.m, self.tok, self.lin = m, tok, lin
        self.LS = sorted(lin)
        self.H = next(iter(lin.values())).num_v_heads
        self.SM = {l: SM[l].float().cuda() for l in self.LS}
        self.eos = tok.convert_tokens_to_ids("<|im_end|>")
        self.pad = tok.pad_token_id

    @torch.no_grad()
    def prefill(self, texts):
        xs = [self.tok(t, add_special_tokens=False).input_ids for t in texts]
        L = max(len(x) for x in xs)
        ids = torch.full((len(xs), L), self.pad, dtype=torch.long)
        mask = torch.zeros((len(xs), L), dtype=torch.long)
        for i, x in enumerate(xs):
            ids[i, L - len(x):] = torch.tensor(x)
            mask[i, L - len(x):] = 1
        ids, mask = ids.cuda(), mask.cuda()
        _, cache = feed(self.m, ids, None, mask)
        return cache, mask

    def D_of(self, pre_h, pre_d):
        return {l: (Z.get_S(pre_d, l) - Z.get_S(pre_h, l)).float() for l in self.LS}

    @torch.no_grad()
    def qhat(self, pre, mask, qids):
        """unit read vector at the first query position, clean host: {l: [C,nq,H,K]}"""
        C, nq = mask.shape[0], qids.shape[0]
        cache = expand_cache(copy.deepcopy(pre), nq)
        mk = torch.cat([mask.repeat_interleave(nq, 0), torch.ones(C * nq, qids.shape[1], device="cuda", dtype=mask.dtype)], 1)
        with capture("chunk") as cp:
            feed(self.m, qids.repeat(C, 1), cache, mk)
        qs = cp["q"]
        assert len(qs) == len(self.LS), (len(qs), len(self.LS))
        out = {l: q.view(C, nq, *q.shape[1:]) for l, q in zip(self.LS, qs)}
        del cache
        return out

    def hm(self, arm, l):
        h = arm.get("heads", "slow20")
        return self.SM[l] if h == "slow20" else torch.ones_like(self.SM[l])

    @torch.no_grad()
    def run(self, pre, mask, qids, arms, dl, bs=None):
        """arms: list of specs (kind 'none' = no edit) for one query bucket qids [nq,Lq].  Returns tokens [C, len(arms), nq, NW] (cpu).
        dl: Delta (None if every arm is 'none')."""
        C, nq = mask.shape[0], qids.shape[0]
        G = max(1, (bs or self.ROWS_MAX) // (C * nq))
        outs = []
        for g0 in range(0, len(arms), G):
            ga = arms[g0:g0 + G]
            Gn = len(ga)
            cache = expand_cache(copy.deepcopy(pre), Gn * nq)
            for l in self.LS:
                S = Z.get_S(cache, l)
                S6 = S.view(C, Gn, nq, *S.shape[1:])
                for a, arm in enumerate(ga):
                    if arm["kind"] == "none":
                        continue
                    lyr = arm.get("layers")
                    if lyr is not None and l not in lyr:
                        continue
                    d = dl.delta(arm, l)                                         # [B|1, Q|1, H,K,V]
                    S6[:, a] += d * self.hm(arm, l).view(1, 1, -1, 1, 1)
                    del d
            mk = torch.cat([mask.repeat_interleave(Gn * nq, 0), torch.ones(C * Gn * nq, qids.shape[1], device="cuda", dtype=mask.dtype)], 1)
            lg, cache = feed(self.m, qids.repeat(C * Gn, 1), cache, mk)
            tk = decode(self.m, cache, lg, NW, mk, self.eos)
            outs.append(tk.view(C, Gn, nq, NW).cpu())
            del cache, lg, tk
            torch.cuda.empty_cache()
        return torch.cat(outs, 1)

    def label(self, toks):
        """toks [..., NW] -> (codes ndarray same leading shape, flat list of texts)"""
        flat = toks.reshape(-1, toks.shape[-1]).tolist()
        txt, lab = [], []
        for r in flat:
            r = r[:r.index(self.eos)] if self.eos in r else r
            t = self.tok.decode(r)
            txt.append(t)
            lab.append(LANG_CODE[lang_label(t)])
        return np.array(lab).reshape(toks.shape[:-1]), txt


# ------------------------------------------------------------------------------------------------------------------ arm constructors
def arm(name, kind="diff", **kw):
    d = dict(name=name, kind=kind)
    d.update(kw)
    return d


def block_layers(LS, n, first=True):
    return set(LS[:n]) if first else set(LS[-n:])


# ------------------------------------------------------------------------------------------------------------------ recall-key data
CITIES_SRC = ("Berlin Madrid London Moscow Vienna Dublin Delhi Beijing Shanghai Sydney Toronto Chicago Boston Seattle "
              "Denver Dallas Houston Miami Atlanta Phoenix Detroit Montreal Vancouver Santiago Barcelona Milan Florence "
              "Hamburg Frankfurt Amsterdam Stockholm Budapest Singapore Melbourne Jerusalem Oxford Cambridge Edinburgh "
              "Glasgow Manchester Liverpool Quebec Austin Portland Pittsburgh Baltimore Philadelphia Brooklyn Washington "
              "Cleveland Columbus Cincinnati Milwaukee Minneapolis Charlotte Richmond Sacramento Oakland Buffalo Rochester "
              "Albany Hartford Providence Wellington Victoria Hamilton Orlando Memphis Nashville Geneva Cairo Bangkok "
              "Lisbon Athens Warsaw Prague Seoul Osaka Mumbai Manhattan Berkeley York Kent Bath Lincoln Madison Kansas Texas "
              "Florida Indiana Carolina").split()       # same list as the CITIES pool of an earlier experiment (not released)


def recall_pools(tok):
    """E4's pools, rebuilt (deltarule_ql.build_pools with BOLD=True): names = the NAMES list of an earlier fact-editing benchmark (not released) + EXTRA_NAMES with the modal token length
    (leading space); cities = single-token cities that survive ' **C**' (target token is the bare city)."""
    import facts as FX
    import collections
    names = FX.NAMES + FX.EXTRA_NAMES
    L = collections.Counter(len(tok(" " + n, add_special_tokens=False).input_ids) for n in names).most_common(1)[0][0]
    nm = [n for n in names if len(tok(" " + n, add_special_tokens=False).input_ids) == L]
    cities = [w for w in dict.fromkeys(CITIES_SRC + ["Paris", "Tokyo", "Rome", "Lima", "Oslo", "Cairo", "Prague", "Lisbon"])
              if len(tok(" " + w, add_special_tokens=False).input_ids) == 1
              and len(tok(" " + w + ".", add_special_tokens=False).input_ids) == 2
              and len(tok(w, add_special_tokens=False).input_ids) == 1
              and tok(" **" + w + "**", add_special_tokens=False).input_ids[1] == tok(w, add_special_tokens=False).input_ids[0]][:48]
    return nm, cities


def recall_text(pairs, qname):
    body = "Facts:" + "".join(f" {k} lives in {v}." for k, v in pairs) + f"\nWhere does {qname} live?"
    return USER_OPEN + body + SUFFIX_CLOSE + f"I know that {qname} lives in **", body


def key_positions(tok, text, qname):
    """token positions of the asked name in the question line and in the prefill (the key's attention entries)."""
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    spans = []
    i = text.index(f"Where does {qname} live?") + len("Where does ")
    spans.append((i, i + len(qname)))
    j = text.rindex(f"I know that {qname} lives in") + len("I know that ")
    spans.append((j, j + len(qname)))
    pos = sorted({t for t, (a, b) in enumerate(enc.offset_mapping) for s, e in spans if a < e and b > s})
    return enc.input_ids, pos


def recall_items(tok, n_pairs, n_ctx, seed, nm, cities):
    """n_pairs (host key, donor key) pairs x n_ctx contexts (8 facts; host and donor names both in the context, 6 other names random)."""
    rng = np.random.default_rng(seed)
    assert len(nm) >= 2 * n_pairs, len(nm)
    keys = rng.permutation(len(nm))[:2 * n_pairs]
    items = []
    for p in range(n_pairs):
        hk, dk = int(keys[2 * p]), int(keys[2 * p + 1])
        for c in range(n_ctx):
            others = [x for x in rng.permutation(len(nm)) if x not in (hk, dk)][:6]
            names = [hk, dk] + [int(x) for x in others]
            names = [names[i] for i in rng.permutation(8)]
            cs = rng.permutation(len(cities))[:8]
            pairs = [(nm[a], cities[b]) for a, b in zip(names, cs)]
            host_city = pairs[names.index(hk)][1]
            donor_city = pairs[names.index(dk)][1]
            th, _ = recall_text(pairs, nm[hk])
            td, _ = recall_text(pairs, nm[dk])
            ih, ph = key_positions(tok, th, nm[hk])
            idd, pd = key_positions(tok, td, nm[dk])
            assert len(ih) == len(idd)
            items.append(dict(pair=p, ctx=c, host_name=nm[hk], donor_name=nm[dk], ids_h=ih, ids_d=idd, kpos_h=ph, kpos_d=pd,
                              host_city=host_city, donor_city=donor_city,
                              host_tok=tok(host_city, add_special_tokens=False).input_ids[0], donor_tok=tok(donor_city, add_special_tokens=False).input_ids[0]))
    return items


def key_mask4(T, kpos, Tq=None, dev="cuda", dtype=torch.float32):
    """float additive mask for the full-attention layers: causal, and the key positions masked for every query row STRICTLY after them (the key
    tokens still see themselves).  T = number of key positions; Tq = number of query rows (the last Tq rows; default T).  [1,1,Tq,T]"""
    Tq = T if Tq is None else Tq
    q = torch.arange(T - Tq, T, device=dev)[:, None]
    k = torch.arange(T, device=dev)[None, :]
    ok = k <= q
    for p in kpos:
        ok &= ~((k == p) & (q > p))
    neg = torch.finfo(dtype).min
    return torch.where(ok, torch.zeros((), dtype=dtype, device=dev), torch.full((), neg, dtype=dtype, device=dev))[None, None]
