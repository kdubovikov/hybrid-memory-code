"""pub41 ZN2 driver (audit E2): read-guided vs norm-guided compression of the recurrent state of hybrids and pure linear-attention LMs.  Cluster only.  Registration: [record ZN2, not released].
fp32, TF32 off, fla causal-conv kernels for the hybrids (hybridmem.hybrid_cache.install), batch 1.  One job = one model x one mode/draw.
Per NLL document (fresh Wikipedia, prefix PREFIX = 1536 tokens + CONT = 128 continuation inputs): prefill the prefix (queries / keys of its last 64 positions are captured), run the continuation once
uncompressed (queries / keys of its first 64 positions are captured = the 'upcoming' window), then for every condition copy the cache, replace the recurrent state S of EVERY linear layer by the compressed
S', feed the continuation and score the NLL of the 64 targets read at continuation positions 0..63 (W1, 'next 64 tokens') and 64..127 (W2).  The conv windows and softmax KV caches are never touched.
Compression of one head's state X (canonical layout [dv, dk], key axis last): X' = X V_r V_r^T, V = an orthonormal basis of the key space ordered by importance (columns), r = rank.  Bases:
  ng   : eigenvectors of X^T X (X' = the best rank-r approximation of X; norm-guided; per document and layer)
  rg   : eigenvectors of sum_t q_t q_t^T over the last 64 prefix positions (queries of the uncompressed run; 'recent', deployable, disjoint from the scored windows)  [registered primary read-guided]
  rgqk : the same with the keys added (trace-normalised sum of the query and key Gram matrices; the delta rule also reads the state through k)
  rgf  : eigenvectors of sum_t q_t q_t^T over the continuation positions 0..63 ('upcoming'; an oracle for W1, disjoint from W2)
  plc  : the rg basis of the previous document / unit (a different source; placebo for 'read-guided')
  rnd  : a random orthonormal basis per head (random projection)
Conditions: host, host_rep (S round-tripped through the canonical layout, a no-op), zero (S := 0 in every linear layer), full (rnd basis, r = dk: identity), {ng, rg, rgqk, rgf, plc, rnd} x ranks.
Probes (fact / topic / lang, see experiments.identities.read_span_and_rank.units): the same conditions applied to the state after the source (prefill), then the tail is fed and the readout at its last position is stored raw.
Modes: par (unscored identity and plumbing checks, 3 documents + 3 units per probe), pilot (screen: pilot documents and units), main (draws d1 / d2).  Seeds >= 41200."""
import argparse, copy, gc, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from experiments.identities.read_span_and_rank import units as D
from hybridmem import late_block_swap as ZM
from hybridmem import late_block_swap_units as ZD
from hybridmem import language_classes as CLS
from hybridmem import research_models as Z5
from hybridmem import state_interpolation as W

MODELS = {   # tag -> (hf name, kind)
    "q4b": ("Qwen/Qwen3.5-4B-Base", "hyb"), "olmo": ("allenai/Olmo-Hybrid-7B", "hyb"), "h31": ("m-a-p/1.3B-100B-GatedDeltaNet-hybrid-3-1", "fla"),
    "g13": ("m-a-p/1.3B-100B-GatedDeltaNet-pure", "fla"), "mamba": ("AntonV/mamba2-1.3b-hf", "mamba"),
}
BASES = ["ng", "rg", "rgqk", "rgf", "plc", "rnd"]
WIN = 64
CAP = {"on": False, "cur": None, "hs": {}, "win": ("last", WIN), "data": {}}
LAYOUT = {}      # tag -> "kv" (HF delta rule state [H, dk, dv]) or "vk" (fla state_v_first / Mamba2: [H, dv-like, dk-like])
DEV = "cuda"


# ------------------------------------------------------------------------------------------------ loading and capture
def _rec(q, k, norm):
    """store (q, k) [T, Hs, d] (float32, L2-normalised where the kernel normalises) of the layer CAP['cur'], sliced to the capture window."""
    l = CAP["cur"]
    q, k = q[0].detach().float(), k[0].detach().float()
    if norm:
        q = q * torch.rsqrt((q * q).sum(-1, keepdim=True) + 1e-6)
        k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)
    hs = CAP["hs"][l]
    if q.shape[1] != hs:
        q, k = q.repeat_interleave(hs // q.shape[1], 1), k.repeat_interleave(hs // k.shape[1], 1)
    w = CAP["win"]
    if w[0] == "last":
        q, k = q[-w[1]:], k[-w[1]:]
    elif w[0] == "first":
        q, k = q[:w[1]], k[:w[1]]
    CAP["data"][l] = (q.contiguous(), k.contiguous())


def _wrap_module(mod, names, getqk, norm):
    for nm in names:
        orig = getattr(mod, nm)
        if getattr(orig, "_zn2", False):
            continue

        def f(*a, _o=orig, **kw):
            if CAP["on"]:
                q, k = getqk(a, kw)
                _rec(q, k, norm)
            return _o(*a, **kw)
        f._zn2 = True
        setattr(mod, nm, f)


def load(tag):
    """(model, tokenizer, linear layer indices, modules {layer: module}); installs the q / k capture."""
    name, kind = MODELS[tag]
    if kind == "hyb":
        from hybridmem import hybrid_cache as L35
        fam = L35.family(name)
        L35.install(fam, "fla")
        m, tok = L35.load(name)
        mod = L35.OM if fam == "olmo" else L35.Z.QM
        _wrap_module(mod, ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"], lambda a, kw: (a[0], a[1]), True)
        LAYOUT[tag] = "kv"
    elif kind == "fla":
        from hybridmem import masked_swap as K
        import fla.layers.gated_deltanet as G
        m, tok = Z5.load(name)
        K.install_attend(m)
        _wrap_module(G, ["chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule"], lambda a, kw: (kw["q"], kw["k"]), True)
        LAYOUT[tag] = "vk"
    else:
        import transformers.models.mamba2.modeling_mamba2 as MM
        m, tok = Z5.load(name)
        _wrap_module(MM, ["mamba2_chunk_scan"], lambda a, kw: (a[4], a[3]), False)     # (x, dt, A, B, C, ...): q := C, k := B; feeds always have >= 3 tokens (chunk path)
        LAYOUT[tag] = "vk"
    mods = {}
    for n, mod in m.named_modules():
        if hasattr(mod, "layer_idx") and hasattr(mod, "A_log") and hasattr(mod, "dt_bias"):
            mods[mod.layer_idx] = mod
            CAP["hs"][mod.layer_idx] = getattr(mod, "num_v_heads", None) or mod.num_heads

            def pre(mod_, args, l=mod.layer_idx):
                CAP["cur"] = l
            mod.register_forward_pre_hook(pre)
    lins = sorted(mods)
    return m, tok, lins, mods


class capture:
    def __init__(self, win):
        self.win = win

    def __enter__(self):
        CAP.update(on=True, win=self.win, data={})
        return CAP

    def __exit__(self, *a):
        CAP["on"] = False


def feed_all(m, x, cache=None, keep=None):
    """(logits [T or keep, V] float32, cache).  HF Mamba2 takes / returns the cache as cache_params."""
    kw = {} if keep is None else {"logits_to_keep": keep}
    with torch.no_grad():
        for _ in range(2):
            try:
                if m.config.model_type == "mamba2":
                    o = m(input_ids=x, cache_params=cache, use_cache=True, **kw)
                    return o.logits[0].float(), o.cache_params
                o = m(input_ids=x, past_key_values=cache, use_cache=True, **kw)
                return o.logits[0].float(), o.past_key_values
            except TypeError:
                kw = {}
    raise RuntimeError("feed failed")


# ------------------------------------------------------------------------------------------------ state plumbing
def canon(tag, c, l):
    X = W.get_S(c, l)[0].float()
    return (X.transpose(-1, -2) if LAYOUT[tag] == "kv" else X).contiguous()


def put(tag, c, l, X):
    S = W.get_S(c, l)
    Y = X.transpose(-1, -2) if LAYOUT[tag] == "kv" else X
    Sn = S.clone()
    Sn[0] = Y.to(S.dtype)
    W.set_S(c, l, Sn.contiguous())


def gram_S(X):
    return X.transpose(-1, -2) @ X


def gram_Q(Q):
    return torch.einsum("thd,the->hde", Q, Q)


def tracen(G):
    return G / G.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-30)[:, None, None]


def eig_desc(G):
    return torch.linalg.eigh(G)[1].flip(-1).contiguous()


def rand_ortho(H, d, gen):
    return torch.linalg.qr(torch.randn(H, d, d, device=DEV, generator=gen))[0].contiguous()


def apply_rank(X, V, r):
    Vr = V[:, :, :r]
    return (X @ Vr) @ Vr.transpose(-1, -2)


def ranks_for(dk):
    return [2 ** i for i in range(int(np.log2(dk)))]


def cond_names(dk):
    return ["host", "host_rep", "zero", "full"] + [f"{b}_{r}" for b in BASES for r in ranks_for(dk)]


def make_bases(lins, S0, Qp, Kp, Qf, prev_rg, gen):
    B = {b: {} for b in BASES}
    for l in lins:
        H, dv, dk = S0[l].shape
        B["ng"][l] = eig_desc(gram_S(S0[l]))
        gq = gram_Q(Qp[l])
        B["rg"][l] = eig_desc(gq)
        B["rgqk"][l] = eig_desc(tracen(gq) + tracen(gram_Q(Kp[l])))
        B["rgf"][l] = eig_desc(gram_Q(Qf[l]))
        B["rnd"][l] = rand_ortho(H, dk, gen)
    B["plc"] = prev_rg
    return B


def compressed_cache(tag, c0, lins, S0, cond, B, dk):
    """copy of c0 with the state of every linear layer replaced according to `cond`; returns (cache, retained energy fraction or None)."""
    c = copy.deepcopy(c0)
    if cond == "host":
        return c, None
    num = den = 0.0
    for l in lins:
        X = S0[l]
        if cond == "host_rep":
            Y = X
        elif cond == "zero":
            Y = torch.zeros_like(X)
        else:
            if cond == "full":
                b, r = "rnd", dk
            else:
                b, r = cond.rsplit("_", 1)[0], int(cond.rsplit("_", 1)[1])
            V = B[b][l]
            Y = apply_rank(X, V, r)
        num = num + (Y * Y).sum()
        den = den + (X * X).sum()
        put(tag, c, l, Y)
    return c, float(num / den.clamp_min(1e-30))


# ------------------------------------------------------------------------------------------------ one NLL document
def nll_of(lg, tgt):
    lp = torch.log_softmax(lg, -1)
    return -lp[torch.arange(lg.shape[0], device=lg.device), tgt]


def run_doc(tag, m, lins, doc, prev_rg, gen, par=False):
    ids = doc["ids"]
    P = D.PREFIX
    x_pre = torch.tensor([ids[:P]], device=DEV)
    x_con = torch.tensor([ids[P:P + D.CONT]], device=DEV)
    tgt = torch.tensor(ids[P + 1:P + 1 + D.CONT], device=DEV)
    with capture(("last", WIN)):
        _, c0 = feed_all(m, x_pre, keep=1)
        Qp = {l: CAP["data"][l][0] for l in lins}
        Kp = {l: CAP["data"][l][1] for l in lins}
    S0 = {l: canon(tag, c0, l) for l in lins}
    dk = S0[lins[0]].shape[-1]
    assert all(S0[l].shape[-1] == dk for l in lins) and all(Qp[l].shape[-1] == dk for l in lins), (dk, [tuple(Qp[l].shape) for l in lins[:2]], tuple(S0[lins[0]].shape))
    c = copy.deepcopy(c0)
    with capture(("first", WIN)):
        lg_h, _ = feed_all(m, x_con, c)
        Qf = {l: CAP["data"][l][0] for l in lins}
        Kf = {l: CAP["data"][l][1] for l in lins}
    B = make_bases(lins, S0, Qp, Kp, Qf, prev_rg, gen)
    names = cond_names(dk)
    w1, w2, en, lg0 = [], [], [], {}
    for cond in names:
        if cond.startswith("plc") and prev_rg is None:
            w1.append(float("nan")); w2.append(float("nan")); en.append(None)
            continue
        cc, e = compressed_cache(tag, c0, lins, S0, cond, B, dk) if cond != "host" else (None, None)
        if cond == "host":
            lg = lg_h
            e = None
        else:
            lg, _ = feed_all(m, x_con, cc)
            del cc
        nl = nll_of(lg, tgt)
        w1.append(float(nl[:WIN].mean()))
        w2.append(float(nl[WIN:].mean()))
        en.append(e)
        if cond in ("host", "host_rep", "full"):
            lg0[cond] = lg.detach().clone() if par else None
        if par and cond == "zero":
            lg0[cond] = lg.detach().clone()
    out = dict(id=doc["id"], w1=w1, w2=w2, en=en, dk=dk)
    if par:
        chk = {}
        with torch.no_grad():
            lg_one, _ = feed_all(m, torch.tensor([ids[:P + D.CONT]], device=DEV))
            nl_one = nll_of(lg_one[P:P + D.CONT], tgt)
            nl_seg = nll_of(lg_h, tgt)
            chk["seg_vs_oneshot_nll_meanabs"] = float((nl_one - nl_seg).abs().mean())
            chk["seg_vs_oneshot_logit_maxabs"] = float((lg_one[P:P + D.CONT] - lg_h).abs().max())
            chk["host_rep_logit_maxabs"] = float((lg0["host_rep"] - lg_h).abs().max())
            chk["full_logit_maxabs"] = float((lg0["full"] - lg_h).abs().max())
            chk["zero_nll_shift"] = float((nll_of(lg0["zero"], tgt) - nl_seg).abs().mean())
            # first-position exactness: a projection onto span{q_0, k_0} of every layer's heads leaves the first continuation position's logits unchanged; a random rank-2 projection does not
            sp, rn = copy.deepcopy(c0), copy.deepcopy(c0)
            for l in lins:
                H = S0[l].shape[0]
                A = torch.stack([Qf[l][0], Kf[l][0]], -1)                      # [H, dk, 2]
                Vs = torch.linalg.qr(A)[0]
                put(tag, sp, l, (S0[l] @ Vs) @ Vs.transpose(-1, -2))
                Vr = B["rnd"][l][:, :, :2]
                put(tag, rn, l, (S0[l] @ Vr) @ Vr.transpose(-1, -2))
            lg_sp, _ = feed_all(m, x_con, sp)
            lg_rn, _ = feed_all(m, x_con, rn)
            chk["span2_pos0_logit_maxabs"] = float((lg_sp[0] - lg_h[0]).abs().max())
            chk["rnd2_pos0_logit_maxabs"] = float((lg_rn[0] - lg_h[0]).abs().max())
            chk["span2_pos1_logit_maxabs"] = float((lg_sp[1] - lg_h[1]).abs().max())
            i1 = names.index
            chk["energy_ng_ge_rnd_r8"] = bool(en[i1("ng_8")] + 1e-4 >= en[i1("rnd_8")])
            chk["energy_ng_ge_rg_r8"] = bool(en[i1("ng_8")] + 1e-4 >= en[i1("rg_8")])
            chk["energy_full"] = en[i1("full")]
        out["chk"] = chk
    prev = B["rg"]
    del S0, c0, B
    return out, prev


# ------------------------------------------------------------------------------------------------ one probe unit
def run_unit(tag, m, lins, u, IDX, TIDX, prev_rg, gen):
    xs = torch.tensor([u["src_h"]], device=DEV)
    xd = torch.tensor([u["src_d"]], device=DEV)
    xt = torch.tensor([u["tail"]], device=DEV)
    w = min(WIN, xs.shape[1])
    with capture(("last", w)):
        _, c0 = feed_all(m, xs, keep=1)
        Qp = {l: CAP["data"][l][0] for l in lins}
        Kp = {l: CAP["data"][l][1] for l in lins}
    S0 = {l: canon(tag, c0, l) for l in lins}
    dk = S0[lins[0]].shape[-1]
    c = copy.deepcopy(c0)
    with capture(("all", 0)):
        lg_h, _ = feed_all(m, xt, c)
        Qf = {l: CAP["data"][l][0] for l in lins}
    B = make_bases(lins, S0, Qp, Kp, Qf, prev_rg, gen)
    names = cond_names(dk)
    raw, en = [], []
    for cond in names:
        if cond == "host":
            lg, e = lg_h, None
        elif cond.startswith("plc") and prev_rg is None:
            raw.append(None)
            en.append(None)
            continue
        else:
            cc, e = compressed_cache(tag, c0, lins, S0, cond, B, dk)
            lg, _ = feed_all(m, xt, cc)
            del cc
        raw.append(ZM.raw_readout(u, lg[-1], IDX, TIDX))
        en.append(e)
    lg_d, c_d = feed_all(m, xd, keep=1)
    lg_d, _ = feed_all(m, xt, c_d)
    don = ZM.raw_readout(u, lg_d[-1], IDX, TIDX)
    meta = {k: u[k] for k in u if k not in ("src_h", "src_d", "tail")}
    meta.update(n_src=len(u["src_h"]), n_tail=len(u["tail"]))
    prev = B["rg"]
    del S0, c0, B, c_d
    return dict(meta=meta, raw=raw, don=don, en=en, dk=dk), prev


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, choices=list(MODELS))
    ap.add_argument("--mode", required=True, choices=["par", "pilot", "main"])
    ap.add_argument("--draw", default="d1", choices=["d1", "d2"])
    ap.add_argument("--parts", default="nll,fact,topic,lang")
    ap.add_argument("--ndocs", type=int, default=0)
    ap.add_argument("--nunits", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    log = lambda s: print(f"[zn2 {a.tag} {a.mode}/{a.draw} {time.time() - t0:.0f}s] {s}", flush=True)   # noqa: E731
    m, tok, lins, mods = load(a.tag)
    which = "pilot" if a.mode in ("par", "pilot") else a.draw
    CL = CLS.build(tok)
    IDX = CLS.to_tensors(CL, DEV)
    from hybridmem import masked_swap as K
    from hybridmem.text import topic_paragraphs as TDD
    cls = K.class_ids(tok)
    TIDX = [torch.tensor(cls[t], device=DEV) for t in TDD.TOPICS]
    log(f"loaded {MODELS[a.tag][0]}: {len(lins)} linear layers, layout {LAYOUT[a.tag]}, GPU {torch.cuda.get_device_name(0)}")
    gen = torch.Generator(device=DEV)
    gen.manual_seed(41250 + {"pilot": 0, "d1": 1, "d2": 2}[which])
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    R = {"tag": a.tag, "model": MODELS[a.tag][0], "mode": a.mode, "draw": which, "lins": lins, "layout": LAYOUT[a.tag], "bases": BASES, "prefix": D.PREFIX, "cont": D.CONT, "win": WIN, "parts": {}}
    par = a.mode == "par"
    for part in a.parts.split(","):
        if part == "lang" and a.tag not in ("q4b", "olmo"):
            continue
        t1 = time.time()
        recs, prev = [], None
        if part == "nll":
            items = D.docs(which, tok)
            n = a.ndocs or (3 if par else len(items))
            items = items[:n]
            for j, doc in enumerate(items):
                r, prev = run_doc(a.tag, m, lins, doc, prev, gen, par)
                recs.append(r)
                if j % 8 == 0:
                    log(f"nll doc {j}/{len(items)} ({(time.time() - t1) / (j + 1):.1f}s/doc)")
                    R["parts"][part] = recs
                    out.write_text(json.dumps(R))
        else:
            items = D.BUILD[part](which, tok)
            n = a.nunits or (3 if par else len(items))
            if part == "lang" and a.mode == "main" and not a.nunits:
                items = [u for u in items if u["topic"] in {"d1": [0, 1], "d2": [4, 5]}[a.draw]]
            items = items[:n]
            for j, u in enumerate(items):
                r, prev = run_unit(a.tag, m, lins, u, IDX, TIDX, prev, gen)
                recs.append(r)
                if j % 8 == 0:
                    log(f"{part} unit {j}/{len(items)} ({(time.time() - t1) / (j + 1):.1f}s/unit)")
        R["parts"][part] = recs
        R["dk"] = recs[0]["dk"]
        R["conds"] = cond_names(R["dk"])
        R.setdefault("timing", {})[part] = time.time() - t1
        out.write_text(json.dumps(R))
        log(f"{part} done: {len(recs)} items, {time.time() - t1:.0f}s")
    R["t_total_s"] = time.time() - t0
    R["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    out.write_text(json.dumps(R))
    log("done")
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
