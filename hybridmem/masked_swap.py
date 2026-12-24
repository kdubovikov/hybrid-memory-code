"""The masked state swap for Gated DeltaNet and DeltaNet: `run_seg2` runs filler and question with the fact line hidden from every softmax layer, `cond_item` applies each condition (donor state, matched noise, ...).

pub38 ZK4 library: softmax-dose ladder in a second family (m-a-p 1.3B DeltaNet ladder) with a placement control (fact hidden from a subset of the softmax layers)
and a content-type contrast (topic labelling next to keyed facts).  Seeds >= 38400.  Builds on hybridmem.softmax_ladder (items, state edits, replacement attention); changes:
  * `attend` takes a layer subset: the hidden key ranges apply only in the softmax layers named by HIDE['layers'] (None = all); the current layer comes from a pre-hook;
  * `lin_modules2` finds the linear layers of non-gated DeltaNet too (hybridmem.state_interpolation.lin_modules needs A_log / dt_bias);
  * `cond_item` runs a list of (visibility configuration, operation) conditions on one cached host run with any readout (fact logits or topic class masses).
Pure-python helpers are checked in `selftest()`; the models only on the cluster."""
from __future__ import annotations
import contextlib, copy, math, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import softmax_ladder as J  # noqa: E402
from hybridmem import research_models as Z   # noqa: E402
from hybridmem import state_interpolation as W  # noqa: E402
from hybridmem.text import topic_paragraphs as TD  # noqa: E402

SEED = 38400
DN_FAM = "m-a-p/1.3B-100B-DeltaNet-"
GDN_FAM = "m-a-p/1.3B-100B-GatedDeltaNet-"
MODELS = {  # tag -> (hf name, softmax layers of 24, family)
    "d13": (DN_FAM + "pure", 0, "dn"), "d241": (DN_FAM + "hybrid-24-1", 1, "dn"), "d121": (DN_FAM + "hybrid-12-1", 2, "dn"),
    "d61": (DN_FAM + "hybrid-6-1", 4, "dn"), "d31": (DN_FAM + "hybrid-3-1", 8, "dn"),
    "g13": (GDN_FAM + "pure", 0, "gdn"), "h241": (GDN_FAM + "hybrid-24-1", 1, "gdn"), "h121": (GDN_FAM + "hybrid-12-1", 2, "gdn"),
    "h61": (GDN_FAM + "hybrid-6-1", 4, "gdn"), "h31": (GDN_FAM + "hybrid-3-1", 8, "gdn")}
LADDERS = {"dn": ["d13", "d241", "d121", "d61", "d31"], "gdn": ["g13", "h241", "h121", "h61", "h31"]}
GAPS = [128, 512, 1024]                  # primary gaps of the facts arm (registered)
GAPS_F = [0, 128, 512, 1024]             # scored facts jobs also run gap 0 (Addendum A1, descriptive; the primary facts quantities use GAPS only)
GAPS_T = [0, 128, 512, 1024]
READ_F = ["cf", "true", "dist_ans", "logsumexp", "argmax_id"]


# ------------------------------------------------------------------------------------------------ softmax attention with hidden keys in a layer subset
HIDE = {"ranges": [], "layers": None, "cur": None}


@contextlib.contextmanager
def hiding(ranges, layers=None):
    old = (HIDE["ranges"], HIDE["layers"])
    HIDE["ranges"] = [tuple(r) for r in ranges]
    HIDE["layers"] = None if layers is None else frozenset(layers)
    try:
        yield
    finally:
        HIDE["ranges"], HIDE["layers"] = old


def attend(q, k, v, causal=True, window_size=(-1, -1), **kw):
    """as hybridmem.softmax_ladder.attend (explicit fp32 softmax, bottom-right causal, hidden key ranges for queries at positions >= range end), but the ranges apply only in the
    softmax layers HIDE['layers'] (None = every layer); the current softmax layer index is HIDE['cur'] (set by a pre-hook)."""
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
    if HIDE["layers"] is None or HIDE["cur"] in HIDE["layers"]:
        for (a, b) in HIDE["ranges"]:
            bad = bad | ((kj >= a) & (kj < b) & (qi >= b))
    s = s.masked_fill(bad[None, None], float("-inf"))
    p = torch.softmax(s, -1)
    return torch.matmul(p, vf).transpose(1, 2).to(q.dtype).contiguous()


def install_attend(m):
    """replace fla.layers.attn.flash_attn_func by `attend` and register the pre-hooks that tell it which softmax layer is running.  Returns the softmax layer indices."""
    import importlib
    mod = importlib.import_module("fla.layers.attn")
    mod.flash_attn_func = attend
    soft = []
    for i, lay in enumerate(m.model.layers):
        if type(lay.attn).__name__ == "Attention":
            soft.append(i)
            lay.attn.register_forward_pre_hook(lambda mod_, args, kwargs, i=i: HIDE.__setitem__("cur", i), with_kwargs=True)
    return soft


def attend_selftest():
    """layer subset: hiding in a subset equals hiding everywhere for those layers and nothing elsewhere; no layer set equals J.attend; empty ranges equal none."""
    import torch
    g = torch.Generator().manual_seed(2)
    q, k, v = (torch.randn(1, 40, 8, 16, generator=g) for _ in range(3))
    out = {}
    with J.hiding([(5, 12)]):
        ref = J.attend(q[:, 25:], k, v)
    with hiding([(5, 12)]):
        HIDE["cur"] = 3
        a = attend(q[:, 25:], k, v)
    out["vs_J_all_layers"] = float((a - ref).abs().max())
    with hiding([(5, 12)], layers=[7]):
        HIDE["cur"] = 3
        b = attend(q[:, 25:], k, v)
        HIDE["cur"] = 7
        c = attend(q[:, 25:], k, v)
    with hiding([]):
        HIDE["cur"] = 7
        d = attend(q[:, 25:], k, v)
    out["subset_off_layer_equals_plain"] = float((b - d).abs().max())
    out["subset_on_layer_equals_hidden"] = float((c - ref).abs().max())
    assert max(v_ for k_, v_ in out.items()) < 1e-6 and float((c - d).abs().max()) > 1e-3, out
    HIDE["cur"] = None
    return out


def lin_modules2(m):
    """layer_idx -> (module, kind) for every (Gated) DeltaNet layer of an fla model (gated or not)."""
    out = {}
    for n, mod in m.named_modules():
        if type(mod).__name__ in ("GatedDeltaNet", "DeltaNet") and hasattr(mod, "layer_idx"):
            out[mod.layer_idx] = (mod, "fla")
    return out


# ------------------------------------------------------------------------------------------------ configurations
def placement_sets(soft):
    """blind subsets of the softmax layers `soft` (sorted) for the placement control: name -> layer tuple.  |S| = 1: none; 2: each layer alone; 4: early / late halves and the
    two alternating halves; 8: early / late halves of four and the even / odd positions."""
    n = len(soft)
    if n == 2:
        return {"hb_e": (soft[0],), "hb_l": (soft[1],)}
    if n == 4:
        return {"hb_e": tuple(soft[:2]), "hb_l": tuple(soft[2:]), "hb_a": (soft[0], soft[2]), "hb_b": (soft[1], soft[3])}
    if n == 8:
        return {"hb_e": tuple(soft[:4]), "hb_l": tuple(soft[4:]), "hb_a": tuple(soft[0::2]), "hb_b": tuple(soft[1::2])}
    return {}


def make_cfgs(soft, placement=True, ops_full=("id", "sw", "rsw", "rswm", "dist"), ops_part=("id", "sw", "rsw", "rswm")):
    """list of dict(name, hid, layers, ops) for one model: vis (nothing hidden), hid (hidden in every softmax layer), placement subsets (hybrids)."""
    c = [dict(name="vis", hid=False, layers=None, ops=ops_full), dict(name="hid", hid=True, layers=None, ops=ops_full)]
    if placement and soft:
        for nm, ly in placement_sets(soft).items():
            c.append(dict(name=nm, hid=True, layers=ly, ops=ops_part))
    return c


def cond_names(cfgs):
    return [f"{c['name']}_{op}" for c in cfgs for op in c["ops"]]


# ------------------------------------------------------------------------------------------------ readouts
def readout_fact(lg, it):
    import torch
    return [float(lg[it["ci"]]), float(lg[it["ti"]]), float(lg[it["di"]]), float(torch.logsumexp(lg, 0)), int(lg.argmax())]


def class_ids(tok):
    """topic -> sorted list of first-piece token ids of its label words (leading-space words); asserts >= 2 distinct ids per class and disjointness across classes."""
    out = {}
    for t in TD.TOPICS:
        out[t] = sorted({Z.first_id(tok, w) for w in TD.LABELS[t]})
        assert len(out[t]) >= 2, (t, out[t])
    allids = [i for t in TD.TOPICS for i in out[t]]
    assert len(allids) == len(set(allids)), "label first tokens overlap across classes"
    return out


def readout_topic(lg, cls):
    """log of the next-token probability mass of each of the ten classes' label-token sets, in TD.TOPICS order."""
    import torch
    lp = torch.log_softmax(lg.float(), -1)
    return [float(torch.logsumexp(lp[torch.tensor(cls[t], device=lp.device)], 0)) for t in TD.TOPICS]


# ------------------------------------------------------------------------------------------------ items
def ids_cont(tok, dev="cuda"):
    """token ids of a string as it would be tokenised in the middle of a text (no dummy-prefix space): tokenise 'x' + s and drop the first token."""
    import torch
    def f(s):
        a = tok("x", add_special_tokens=False).input_ids
        b = tok("x" + s, add_special_tokens=False).input_ids
        assert b[:len(a)] == a, (a, b[:4])
        return torch.tensor(b[len(a):], device=dev)[None]
    return f


def build_topic_item(tok, ids, host, donor, rng, gaps=GAPS_T):
    """host / donor = (topic, paragraph index, text).  seg1 = demo prefix + 'Text: ' + passage (the hidden range is that last line); seg2 = topic-neutral filler of g tokens + '\\nTopic:'.
    The prefix and the passage line are tokenised jointly (the boundary is a newline, so the split is stable; asserted)."""
    import torch
    cont = ids_cont(tok)
    pre_s = TD.demo_prefix()
    pre = ids(pre_s)
    n0 = pre.shape[1]
    out = {}
    for nm, (tp, pi, tx) in (("h", host), ("d", donor)):
        full = ids(pre_s + f"Text: {tx}")
        assert bool((full[0, :n0] == pre[0]).all()), "prefix tokenisation is not stable"
        out["seg1_" + nm] = full
        out["hid_" + nm] = (n0, full.shape[1])
    seg2 = {}
    for g in gaps:
        f = ids(TD.neutral_text(tok, g, rng)) if g > 0 else None
        q = cont("\nTopic:")
        seg2[g] = q if f is None else torch.cat([f, q], 1)
    out.update(seg2=seg2, host_topic=host[0], donor_topic=donor[0], host_idx=TD.TOPICS.index(host[0]), donor_idx=TD.TOPICS.index(donor[0]),
               host_para=host[1], donor_para=donor[1])
    return out


def topic_rows(which, n=16):
    """ordered (host, donor) rows: both directions of the 16 pairs of `which`."""
    rows = []
    for pid, a, b in TD.pairs(which, n):
        rows.append((pid + "a", pid, a, b))
        rows.append((pid + "b", pid, b, a))
    return rows


# ------------------------------------------------------------------------------------------------ one cached host run -> all conditions
def run_seg2(m, cache, i2, hide, layers=None):
    c = copy.deepcopy(cache)
    with hiding(hide, layers):
        lg, cc = W.feed(m, i2, c)
    return lg[0], cc


def cond_item(m, lins, it, gaps, cfgs, seed, readout):
    """All conditions of `cfgs` (see make_cfgs) for one item at every gap.  Conditions: id (host run), sw (all linear heads' state := the donor run's; host conv and cache kept),
    rsw (host state + random tensor of the swap's per-head Frobenius norm), rswm (the same tensor rescaled per config and gap so that the read-position state difference over all
    heads equals the swap's; coefficient clipped to [0.25, 16]), dist (the donor's own run).  Returns LG [gaps, conds, n_read], DN [gaps, conds] (||S - S_id|| of the same
    configuration at the read position, all heads), SC [gaps, cfgs] rswm coefficients, D0 (||D|| over all heads), chk."""
    import torch
    cn = cond_names(cfgs)
    ch = W.feed(m, it["seg1_h"])[1]
    cd = W.feed(m, it["seg1_d"])[1]
    D = {l: W.get_S(ch, l).float() - W.get_S(cd, l).float() for l in lins}
    Dn = {l: J.head_norm(D[l]) for l in lins}
    gen = torch.Generator(device="cuda")
    gen.manual_seed(seed)
    R = {}
    for l in lins:
        r_ = torch.randn(D[l].shape, generator=gen, device="cuda")
        R[l] = r_ * (Dn[l] / J.head_norm(r_).clamp_min(1e-12)).view(1, -1, *([1] * (r_.dim() - 2)))
    for l in lins:                                            # the random tensor has the swap's per-head Frobenius norm (asserted)
        assert float((J.head_norm(R[l]) - Dn[l]).abs().max()) <= 1e-3 * float(Dn[l].max().clamp_min(1e-12)), l
    D0 = J.state_diff(ch, cd, lins)
    sw = copy.deepcopy(ch); W.interpolate(sw, cd, lins, "all", 0.0)
    rs = J.add_to_state(copy.deepcopy(ch), R, lins, None, 1.0)
    hh, hd = [it["hid_h"]], [it["hid_d"]]
    LG, DN = None, np.full((len(gaps), len(cn)), np.nan, np.float32)
    SC = np.full((len(gaps), len(cfgs)), np.nan, np.float32)
    chk = {"lam1": 0.0, "empty_hide": 0.0, "hid_vs_vis": 0.0}
    for gi, g in enumerate(gaps):
        i2 = it["seg2"][g]
        for ci_, c in enumerate(cfgs):
            hide, hide_d, ly = (hh, hd, c["layers"]) if c["hid"] else ([], [], None)
            res = {}

            def put(op, lg, cc, ref):
                nonlocal LG
                v = readout(lg, it)
                if LG is None:
                    LG = np.full((len(gaps), len(cn), len(v)), np.nan, np.float32)
                k = cn.index(f"{c['name']}_{op}")
                LG[gi, k] = v
                res[op] = (lg, cc)
                if ref is not None:
                    DN[gi, k] = J.state_diff(cc, ref, lins)
            lg, cc = run_seg2(m, ch, i2, hide, ly); put("id", lg, cc, None)
            ref = cc
            if c["name"] == "vis" and gi == 0:
                chk["empty_hide"] = float((run_seg2(m, ch, i2, [], None)[0] - lg).abs().max())
                one = copy.deepcopy(ch); W.interpolate(one, cd, lins, "all", 1.0)
                chk["lam1"] = float((run_seg2(m, one, i2, [], None)[0] - lg).abs().max())
            if c["name"] == "vis":
                lg_vis = lg
            if c["name"] == "hid":
                chk["hid_vs_vis"] = max(chk["hid_vs_vis"], float((lg - lg_vis).abs().max()))
            for op in c["ops"]:
                if op == "id":
                    continue
                if op == "sw":
                    lg_, cc_ = run_seg2(m, sw, i2, hide, ly); put("sw", lg_, cc_, ref)
                elif op == "rsw":
                    lg_, cc_ = run_seg2(m, rs, i2, hide, ly); put("rsw", lg_, cc_, ref)
                elif op == "rswm":
                    sc = float(np.clip(DN[gi, cn.index(f"{c['name']}_sw")] / max(DN[gi, cn.index(f"{c['name']}_rsw")], 1e-9), 0.25, 16.0)); SC[gi, ci_] = sc
                    rm = J.add_to_state(copy.deepcopy(ch), R, lins, None, sc)
                    lg_, cc_ = run_seg2(m, rm, i2, hide, ly); put("rswm", lg_, cc_, ref)
                elif op == "dist":
                    lg_, cc_ = run_seg2(m, cd, i2, hide_d, ly); put("dist", lg_, cc_, ref)
    return LG, DN, SC, D0, chk


def selftest():
    sp = TD.selftest()
    c = make_cfgs([2, 5, 8, 11, 14, 17, 20, 23])
    assert [x["name"] for x in c] == ["vis", "hid", "hb_e", "hb_l", "hb_a", "hb_b"], c
    ps = placement_sets([2, 5, 8, 11, 14, 17, 20, 23])
    assert all(len(v) == 4 for v in ps.values()) and set(ps["hb_e"]) | set(ps["hb_l"]) == set(range(2, 24, 3)) and set(ps["hb_a"]) | set(ps["hb_b"]) == set(range(2, 24, 3))
    assert set(ps["hb_e"]) & set(ps["hb_l"]) == set() and set(ps["hb_a"]) & set(ps["hb_b"]) == set()
    assert len(placement_sets([6, 11, 17, 23])["hb_a"]) == 2 and placement_sets([23]) == {} and set(placement_sets([11, 23])) == {"hb_e", "hb_l"}
    assert len(cond_names(c)) == 10 + 16
    r = topic_rows("A")
    assert len(r) == 32 and len({x[1] for x in r}) == 16
    return {"topics": sp, "n_conds_h31": len(cond_names(c)), "rows": len(r)}


if __name__ == "__main__":
    print(selftest())
    try:
        print(attend_selftest())
    except ImportError as e:
        print("attend_selftest needs torch:", e)
