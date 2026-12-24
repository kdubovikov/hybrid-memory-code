"""Shared code of the ladder experiments: prompt items (instructions, demonstrations, fact line, filler, question), the masked state swap and its controls for the Gated DeltaNet series.

pub37 ZJ3 library: do softmax layers evict content from the recurrent state?  1.3B GDN ladder (0 / 1 / 2 / 4 / 8 softmax layers) + matched transformer.
Seeds >= 37300.  Cluster only for models (the pure-python helpers are checked in `selftest()` with a fake tokenizer).

Parts (all reuse Z5 / ZB5 code: hybridmem.research_models, hybridmem.state_interpolation, hybridmem.fact_specificity):
  * `attend`: replacement for fla.layers.attn.flash_attn_func.  kvmask.attend (installed by hybridmem.arch) assumes Tq == Tk and breaks when a
    multi-token segment 2 is fed on a cached prefix.  This one is the same explicit fp32 softmax, bottom-right aligned causal mask (Tq <= Tk), plus an optional
    set of key ranges hidden from every query (queries at positions >= the end of the range), in all softmax layers at once.
  * state edits on a cached segment-1 run (swap all linear heads to the donor's state; slow-30 % dial; norm-matched random directions);
  * a language-continuation stage (passage in language X, state from a passage in language Y).
"""
from __future__ import annotations
import copy, contextlib, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import research_models as Z   # noqa: E402
from hybridmem import state_interpolation as W  # noqa: E402

SEED = 37300
GDN = "m-a-p/1.3B-100B-GatedDeltaNet-"
MODELS = {  # tag -> (hf name, number of softmax layers of 24)
    "g13": (GDN + "pure", 0), "h241": (GDN + "hybrid-24-1", 1), "h121": (GDN + "hybrid-12-1", 2),
    "h61": (GDN + "hybrid-6-1", 4), "h31": (GDN + "hybrid-3-1", 8), "tf13": ("fla-hub/transformer-1.3B-100B", 24)}
LADDER = ["g13", "h241", "h121", "h61", "h31"]
GAPS = [128, 512, 1024]
CN_LIN = ["vis_id", "vis_sw", "vis_rsw", "vis_rswm", "vis_d2", "vis_rd2", "vis_rd2m", "vis_dist",
          "hid_id", "hid_sw", "hid_rsw", "hid_rswm", "hid_d2", "hid_rd2", "hid_rd2m", "hid_dist"]
CN_TF = ["vis_id", "hid_id"]
LG_FIELDS = ["cf", "true", "dist_ans", "logsumexp", "argmax_id"]
GEN_N = 40


# ------------------------------------------------------------------------------------------------ softmax attention with hidden keys
HIDE = {"ranges": []}      # key position ranges [a, b) invisible to queries at positions >= b, in every softmax layer


@contextlib.contextmanager
def hiding(ranges):
    old = HIDE["ranges"]
    HIDE["ranges"] = [tuple(r) for r in ranges]
    try:
        yield
    finally:
        HIDE["ranges"] = old


def attend(q, k, v, causal=True, window_size=(-1, -1), **kw):
    """flash_attn_func replacement: q [B,Tq,H,D], k / v [B,Tk,Hkv,D] (cached prefix + new tokens, Tq <= Tk), causal bottom-right aligned, full window,
    explicit fp32 softmax (same maths as kvmask.attend when Tq == Tk), keys in HIDE['ranges'] removed for queries at absolute position >= range end."""
    import torch
    assert causal and tuple(window_size) == (-1, -1) and not kw.get("softmax_scale"), (causal, window_size, kw)
    B, Tq, H, D = q.shape
    Tk = k.shape[1]
    assert Tq <= Tk, (Tq, Tk)
    r = H // k.shape[2]
    if r > 1:
        k, v = k.repeat_interleave(r, 2), v.repeat_interleave(r, 2)
    qf, kf, vf = (x.float().transpose(1, 2) for x in (q, k, v))
    s = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(D)
    qi = (torch.arange(Tq, device=q.device) + (Tk - Tq))[:, None]
    kj = torch.arange(Tk, device=q.device)[None, :]
    bad = kj > qi
    for (a, b) in HIDE["ranges"]:
        bad = bad | ((kj >= a) & (kj < b) & (qi >= b))
    s = s.masked_fill(bad[None, None], float("-inf"))
    p = torch.softmax(s, -1)
    return torch.matmul(p, vf).transpose(1, 2).to(q.dtype).contiguous()


def install_attend():
    import importlib
    mod = importlib.import_module("fla.layers.attn")
    mod.flash_attn_func = attend
    return mod


def attend_selftest():
    """attend == kvmask.attend (Tq == Tk), segmented causal == full causal, hiding a range equals explicit masking, empty hide == none."""
    import torch
    from hybridmem.kernels import kvmask
    g = torch.Generator().manual_seed(1)
    q, k, v = (torch.randn(1, 40, 8, 16, generator=g) for _ in range(3))
    kvmask.CUR["l"] = 0
    a = attend(q, k, v)
    b = kvmask.attend(q, k, v)
    e1 = float((a - b).abs().max())
    seg = torch.cat([attend(q[:, :25], k[:, :25], v[:, :25]), attend(q[:, 25:], k, v)], 1)
    e2 = float((seg - a).abs().max())
    with hiding([(5, 12)]):
        h = attend(q[:, 25:], k, v)
    kk, vv = k.clone(), v.clone()
    s = torch.matmul(q[:, 25:].transpose(1, 2), k.transpose(1, 2).transpose(-1, -2)) / 4.0
    qi = (torch.arange(15) + 25)[:, None]; kj = torch.arange(40)[None, :]
    bad = (kj > qi) | ((kj >= 5) & (kj < 12))
    p = torch.softmax(s.masked_fill(bad[None, None], float("-inf")), -1)
    ref = torch.matmul(p, v.transpose(1, 2)).transpose(1, 2)
    e3 = float((h - ref).abs().max())
    with hiding([]):
        e4 = float((attend(q[:, 25:], k, v) - a[:, 25:]).abs().max())
    assert max(e1, e2, e3, e4) < 1e-5 and float((h - a[:, 25:]).abs().max()) > 1e-3, (e1, e2, e3, e4)
    return dict(vs_kvmask=e1, segmented=e2, hide_vs_explicit=e3, empty_hide=e4)


# ------------------------------------------------------------------------------------------------ facts and items
def pool_facts():
    FO = W.facts_ext()
    from hybridmem import fact_specificity as B5
    FN = B5.fresh_facts()
    F = [f for f in FO + FN if f[2] != f[1]]
    seen = set()
    out = []
    for f in F:
        if (f[0], f[1]) in seen:
            continue
        seen.add((f[0], f[1]))
        out.append(f)
    return out


def split_pool(F, seed=SEED, ncal=24, nA=56, nB=56):
    rng = np.random.default_rng(seed)
    perm = rng.permutation(len(F))
    return {"cal": [F[j] for j in perm[:ncal]], "A": [F[j] for j in perm[ncal:ncal + nA]], "B": [F[j] for j in perm[ncal + nA:ncal + nA + nB]],
            "rest": [F[j] for j in perm[ncal + nA + nB:]]}


def ids_fn(tok, dev="cuda"):
    import torch
    return lambda s: torch.tensor(tok(s, add_special_tokens=False).input_ids, device=dev)[None]


def known_demos(tok):
    return W.demo_texts(tok, np.random.default_rng(SEED + 1))


def build_item(tok, ids, F, f, rng, demos, gaps=GAPS):
    """Everything an item needs, as id tensors (built identically for every model sharing the tokenizer).
    seg1 = pre (header + demos) + fact line;  the fact line (host: cf answer; donor: a distractor fact about another subject) is the hidden range."""
    import torch
    for _ in range(60):
        cf, sub, ans2 = W.pick_cf_and_dist(F, f, rng)
        ci, ti, di = Z.first_id(tok, cf), Z.first_id(tok, f[2]), Z.first_id(tok, ans2)
        if len({ci, ti, di}) == 3:
            break
    else:
        return None
    pre = ids("Answer according to the text.\n\n" + "".join(d + "\n\n" for d in demos))
    fh, fd = ids(f"Text: In this story, {f[4]} {cf}."), ids(f"Text: In this story, {sub[4]} {ans2}.")
    n0 = pre.shape[1]
    return dict(subject=f[1], rel=f[0], true=f[2], cf=cf, dist_subject=sub[1], dist_ans=ans2, ci=ci, ti=ti, di=di,
                seg1_h=torch.cat([pre, fh], 1), seg1_d=torch.cat([pre, fd], 1), hid_h=(n0, n0 + fh.shape[1]), hid_d=(n0, n0 + fd.shape[1]),
                seg2={g: ids(Z.filler_text(tok, g, rng) + f"\nQuestion: {f[3]}") for g in gaps})


def known_filter(m, tok, ids, facts, demos):
    out = []
    for f in facts:
        lg = Z.last_logits(m, ids(W.noctx_prompt(demos, f[3])))
        if int(lg.argmax().item()) == Z.first_id(tok, f[2]):
            out.append((f[0], f[1]))
    return out


# ------------------------------------------------------------------------------------------------ state edits
def state_diff(c1, c2, lins, mask=None):
    import torch
    t = 0.0
    for l in lins:
        d = W.get_S(c1, l).float() - W.get_S(c2, l).float()
        if mask is not None:
            d = d * mask[l].to(d.device).view(1, -1, *([1] * (d.dim() - 2)))
        t += float(d.pow(2).sum())
    return t ** 0.5


def add_to_state(host, deltas, lins, mask, coef):
    """in place on `host`: S += coef * delta on masked heads (mask None = all heads)."""
    import torch
    for l in lins:
        SH = W.get_S(host, l)
        if mask is None:
            out = SH.float() + coef * deltas[l]
        else:
            mk = mask[l].to(SH.device).view(1, -1, *([1] * (SH.dim() - 2)))
            out = torch.where(mk, SH.float() + coef * deltas[l], SH.float())
        W.set_S(host, l, out.to(SH.dtype))
    return host


def head_norm(S):
    return S.float().flatten(2).norm(dim=-1)


def slow_mask(m, mods, lins, tok, ids, cal_facts, F, demos, frac=0.30):
    """slow-30 % linear heads by rho(64) pooled over layers, calibrated on cal facts only (never scored)."""
    import torch
    full = []
    for i, f in enumerate(cal_facts):
        r = np.random.default_rng(SEED + 50 + i)
        cf, sub, ans2 = W.pick_cf_and_dist(F, f, r)
        full.append(torch.cat([ids(W.seg1_text(demos, f[4], cf)), ids(Z.filler_text(tok, 128, r) + f"\nQuestion: {f[3]}")], 1))
    rho = W.retention_rho(m, mods, full)
    fr = rho.flatten()
    n = int(round(frac * fr.numel()))
    sel = torch.zeros(fr.numel(), dtype=torch.bool)
    sel[fr.argsort(descending=True)[:n]] = True
    return {l: sel.view(len(lins), -1)[k] for k, l in enumerate(lins)}, n, float(fr[sel].mean()), float(fr.mean())


# ------------------------------------------------------------------------------------------------ one cache -> one readout
def run_seg2(m, cache, i2, hide):
    """copy of `cache`, feed segment 2 with `hide` = list of key ranges hidden from every softmax query; returns (logits [V], cache)."""
    c = copy.deepcopy(cache)
    with hiding(hide):
        lg, cc = W.feed(m, i2, c)
    return lg[0], cc


def greedy(m, cache, lg, n, hide):
    import torch
    out = []
    with hiding(hide):
        for _ in range(n):
            t = int(lg.argmax())
            out.append(t)
            lg2, cache = W.feed(m, torch.tensor([[t]], device=lg.device), cache)
            lg = lg2[0]
    return out


def readout(lg, it):
    import torch
    return [float(lg[it["ci"]]), float(lg[it["ti"]]), float(lg[it["di"]]), float(torch.logsumexp(lg, 0)), int(lg.argmax())]


def facts_item(m, mods, lins, mask, it, ii, gaps, cn, seed):
    """All conditions of one item at every gap.  Returns LG [gaps, conds, 5], DN [gaps, conds, 2] (all heads, slow heads: read-position ||S - S_id|| of the same visibility),
    D0 [3] boundary norms (all heads ||D||, slow heads ||D||, slow heads ||R||), checks, SC [gaps, 4] read-matching coefficients."""
    import torch
    ch = W.feed(m, it["seg1_h"])[1]
    LG = np.full((len(gaps), len(cn), 5), np.nan, np.float32)
    DN = np.full((len(gaps), len(cn), 2), np.nan, np.float32)
    D0 = np.full(3, np.nan, np.float32)
    SC = np.full((len(gaps), 4), np.nan, np.float32)          # read-matching coefficients: vis rswm, hid rswm, vis rd2m, hid rd2m
    chk = {"lam1": 0.0, "empty_hide": 0.0, "hid_vs_vis": 0.0}
    hh, hd = [it["hid_h"]], [it["hid_d"]]
    lin = len(lins) > 0
    if lin:
        cd = W.feed(m, it["seg1_d"])[1]
        D = {l: W.get_S(ch, l).float() - W.get_S(cd, l).float() for l in lins}
        Dn = {l: head_norm(D[l]) for l in lins}
        gen = torch.Generator(device="cuda")
        gen.manual_seed(seed)
        R = {}
        for l in lins:
            r_ = torch.randn(D[l].shape, generator=gen, device="cuda")
            R[l] = r_ * (Dn[l] / head_norm(r_).clamp_min(1e-12)).view(1, -1, *([1] * (r_.dim() - 2)))
        D0[:] = [state_diff(ch, cd, lins), state_diff(ch, cd, lins, mask),
                 sum(float((head_norm(R[l]) * mask[l].to("cuda")).pow(2).sum()) for l in lins) ** 0.5]
        assert abs(D0[2] / max(float(sum(float((Dn[l] * mask[l].to("cuda")).pow(2).sum()) for l in lins) ** 0.5), 1e-12) - 1) < 1e-3
    for gi, g in enumerate(gaps):
        i2 = it["seg2"][g]
        res = {}

        def put(name, lg, cc, ref):
            k = cn.index(name)
            LG[gi, k] = readout(lg, it)
            res[name] = (lg, cc)
            if lin and ref is not None:
                DN[gi, k] = [state_diff(cc, ref, lins), state_diff(cc, ref, lins, mask)]
        lg, cc = run_seg2(m, ch, i2, []); put("vis_id", lg, cc, None)
        lg2, cc2 = run_seg2(m, ch, i2, hh); put("hid_id", lg2, cc2, None)
        chk["hid_vs_vis"] = max(chk.get("hid_vs_vis", 0.0), float((lg2 - lg).abs().max()))
        if gi == 0:
            chk["empty_hide"] = float((run_seg2(m, ch, i2, [])[0] - lg).abs().max())
        if not lin:                                           # transformer: visible / hidden identity only
            continue
        ref_v, ref_h = res["vis_id"][1], res["hid_id"][1]
        for vis, hide, ref in (("vis", [], ref_v), ("hid", hh, ref_h)):
            if f"{vis}_sw" in cn:
                sw = copy.deepcopy(ch); W.interpolate(sw, cd, lins, "all", 0.0)
                lg_, cc_ = run_seg2(m, sw, i2, hide); put(f"{vis}_sw", lg_, cc_, ref)
            if f"{vis}_rsw" in cn:
                rs = add_to_state(copy.deepcopy(ch), R, lins, None, 1.0)
                lg_, cc_ = run_seg2(m, rs, i2, hide); put(f"{vis}_rsw", lg_, cc_, ref)
            if f"{vis}_rswm" in cn:                           # read-position matched: coefficient so that ||S - S_id|| over all heads equals the swap's
                sc = float(np.clip(DN[gi, cn.index(f"{vis}_sw"), 0] / max(DN[gi, cn.index(f"{vis}_rsw"), 0], 1e-9), 0.25, 16.0)); SC[gi, 0 if vis == "vis" else 1] = sc
                rs = add_to_state(copy.deepcopy(ch), R, lins, None, sc)
                lg_, cc_ = run_seg2(m, rs, i2, hide); put(f"{vis}_rswm", lg_, cc_, ref)
            if f"{vis}_d2" in cn:
                d2 = add_to_state(copy.deepcopy(ch), D, lins, mask, 1.0)
                lg_, cc_ = run_seg2(m, d2, i2, hide); put(f"{vis}_d2", lg_, cc_, ref)
            if f"{vis}_rd2" in cn:
                rd = add_to_state(copy.deepcopy(ch), R, lins, mask, 1.0)
                lg_, cc_ = run_seg2(m, rd, i2, hide); put(f"{vis}_rd2", lg_, cc_, ref)
            if f"{vis}_rd2m" in cn:                           # same for the slow-30 dial: ||S - S_id|| over slow heads equals the fact arm's
                sc = float(np.clip(DN[gi, cn.index(f"{vis}_d2"), 1] / max(DN[gi, cn.index(f"{vis}_rd2"), 1], 1e-9), 0.25, 16.0)); SC[gi, 2 if vis == "vis" else 3] = sc
                rd = add_to_state(copy.deepcopy(ch), R, lins, mask, sc)
                lg_, cc_ = run_seg2(m, rd, i2, hide); put(f"{vis}_rd2m", lg_, cc_, ref)
            if f"{vis}_dist" in cn:
                lg_, cc_ = run_seg2(m, cd, i2, hd if vis == "hid" else []); put(f"{vis}_dist", lg_, cc_, ref)
        if gi == 0:                                           # lambda = 1 (S_dist + 1 * (S_host - S_dist)) is the identity
            one = copy.deepcopy(ch); W.interpolate(one, cd, lins, "all", 1.0)
            chk["lam1"] = float((run_seg2(m, one, i2, [])[0] - lg).abs().max())
    return LG, DN, D0, chk, SC


# ------------------------------------------------------------------------------------------------ language stage
def lang_conds(m, lins, ids_h, ids_d, seg2, n=GEN_N, which=None):
    """continuation texts (token id lists) for visible / hidden x {host state, donor state, donor's own run}.  Passage hidden = the whole segment 1 of that cache."""
    import torch
    ch = W.feed(m, ids_h)[1]
    cd = W.feed(m, ids_d)[1]
    out = {}
    hh, hd = [(0, ids_h.shape[1])], [(0, ids_d.shape[1])]
    sw = copy.deepcopy(ch)
    if lins:
        W.interpolate(sw, cd, lins, "all", 0.0)
    for vis, h_h, h_d in (("vis", [], []), ("hid", hh, hd)):
        for name, c, hide in (("id", ch, h_h), ("sw", sw, h_h), ("dist", cd, h_d)):
            if name != "id" and not lins:
                continue
            if which is not None and f"{vis}_{name}" not in which:
                continue
            lg, cc = run_seg2(m, c, seg2, hide)
            out[f"{vis}_{name}"] = greedy(m, cc, lg, n, hide)
    return out


def selftest():
    """pure-python checks with a fake tokenizer (no torch needed except attend_selftest, which the cluster job runs)."""
    F = pool_facts()
    assert len(F) > 150, len(F)
    sp = split_pool(F)
    allf = [f for k in sp for f in sp[k]]
    assert len({(f[0], f[1]) for f in allf}) == len(allf) == len(F)
    for k in ("A", "B"):
        assert not ({(f[0], f[1]) for f in sp[k]} & {(f[0], f[1]) for f in sp["cal"]})
    assert not ({(f[0], f[1]) for f in sp["A"]} & {(f[0], f[1]) for f in sp["B"]})
    return {"pool": len(F), **{k: len(v) for k, v in sp.items()}}


if __name__ == "__main__":
    print(selftest())
