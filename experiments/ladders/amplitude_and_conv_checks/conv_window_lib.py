"""pub46 RV1 check B library: donor S only / donor C only / donor S+C at the end of the fact line, with ZK4's masking (fact line hidden from every softmax layer at later
positions).  `cond_item_sc` is a copy of hybridmem.masked_swap.cond_item restricted to the vis / hid configurations, with the conv-window arms added.  The S random tensors come from ZK4's
generator in ZK4's order (so id / sw / rsw / rswm reproduce ZK4's draw-A numbers); the C random tensors come from a second generator (seed >= 46100).
Registration: [record pub46_RV1, not released], section B."""
from __future__ import annotations
import copy, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import softmax_ladder as J  # noqa: E402
from hybridmem import state_interpolation as W  # noqa: E402
from hybridmem import masked_swap as K  # noqa: E402

SEED_C = 46100
CONDS_VIS = ("id", "dist")
CONDS_HID = ("id", "sw", "rsw", "rswm", "swC", "rC", "swSC", "rSC", "dist")


def cond_names():
    return [f"vis_{o}" for o in CONDS_VIS] + [f"hid_{o}" for o in CONDS_HID]


def get_C(cache, l):
    return cache.layers[l].state["conv_state"]


def set_C(cache, l, tup):
    cache.layers[l].state["conv_state"] = tuple(t.clone() for t in tup)


def copy_C(dst, src, lins):
    for l in lins:
        set_C(dst, l, get_C(src, l))
    return dst


def conv_head_view(t, H, W_):
    """view [B, H, -1] of a conv buffer whose channel axis is the one that is not batch and not the window (size W_)."""
    assert t.dim() == 3, t.shape
    if t.shape[-1] == W_ and t.shape[1] != W_:
        x = t.float()                                   # [B, D, W]
    elif t.shape[1] == W_:
        x = t.float().transpose(1, 2)                   # [B, W, D] -> [B, D, W]
    else:
        raise ValueError(f"conv buffer shape {tuple(t.shape)} (window {W_})")
    B, Dc, Wn = x.shape
    assert Dc % H == 0, (Dc, H)
    return x.reshape(B, H, (Dc // H) * Wn)


def conv_random(ch, cd, lins, heads, W_, gen):
    """random tensors RC[l] = tuple over (q, k, v) buffers, each with per-head Frobenius norm equal to that of (C_host - C_donor); returns RC and the displacement norm."""
    import torch
    RC, tot = {}, 0.0
    for l in lins:
        outs = []
        for th, td in zip(get_C(ch, l), get_C(cd, l)):
            dv = conv_head_view(th, heads[l], W_) - conv_head_view(td, heads[l], W_)
            dn = dv.norm(dim=-1)                                                     # [B, H]
            tot += float(dv.pow(2).sum())
            r = torch.randn(th.shape, generator=gen, device=th.device)
            rv = conv_head_view(r, heads[l], W_)
            rn = rv.norm(dim=-1).clamp_min(1e-12)
            scale = (dn / rn)                                                        # [B, H]
            if th.shape[-1] == W_ and th.shape[1] != W_:
                B, Dc, Wn = th.shape
                r = (r.reshape(B, heads[l], Dc // heads[l], Wn) * scale[:, :, None, None]).reshape(B, Dc, Wn)
            else:
                B, Wn, Dc = th.shape
                r = (r.reshape(B, Wn, heads[l], Dc // heads[l]) * scale[:, None, :, None]).reshape(B, Wn, Dc)
            assert float((conv_head_view(r, heads[l], W_).norm(dim=-1) - dn).abs().max()) <= 1e-3 * float(dn.max().clamp_min(1e-12)) + 1e-6, l
            outs.append(r)
        RC[l] = tuple(outs)
    return RC, tot ** 0.5


def add_C(host, RC, lins):
    for l in lins:
        host.layers[l].state["conv_state"] = tuple((t.float() + r).to(t.dtype) for t, r in zip(get_C(host, l), RC[l]))
    return host


def cond_item_sc(m, lins, heads, W_, it, gaps, seed, seed_c, readout):
    """All conditions of cond_names() for one item at every gap.  Returns LG [gaps, conds, n_read], DN [gaps, conds] (S distance at the read position), SC [gaps] (rswm coefficient),
    D0 (||S_h - S_d||), DC0 (||C_h - C_d||), chk (ZK4 checks + new no-op parity of the C and S+C writes)."""
    import torch
    cn = cond_names()
    ch = W.feed(m, it["seg1_h"])[1]
    cd = W.feed(m, it["seg1_d"])[1]
    # ---- S random tensors exactly as hybridmem.masked_swap.cond_item (same generator, same order)
    D = {l: W.get_S(ch, l).float() - W.get_S(cd, l).float() for l in lins}
    Dn = {l: J.head_norm(D[l]) for l in lins}
    gen = torch.Generator(device="cuda"); gen.manual_seed(seed)
    R = {}
    for l in lins:
        r_ = torch.randn(D[l].shape, generator=gen, device="cuda")
        R[l] = r_ * (Dn[l] / J.head_norm(r_).clamp_min(1e-12)).view(1, -1, *([1] * (r_.dim() - 2)))
    for l in lins:
        assert float((J.head_norm(R[l]) - Dn[l]).abs().max()) <= 1e-3 * float(Dn[l].max().clamp_min(1e-12)), l
    D0 = J.state_diff(ch, cd, lins)
    # ---- C random tensors (second generator)
    genc = torch.Generator(device="cuda"); genc.manual_seed(seed_c)
    RC, DC0 = conv_random(ch, cd, lins, heads, W_, genc)
    # ---- patched caches
    sw = copy.deepcopy(ch); W.interpolate(sw, cd, lins, "all", 0.0)                     # donor S, host C, host KV  (ZK4)
    rs = J.add_to_state(copy.deepcopy(ch), R, lins, None, 1.0)
    swC = copy_C(copy.deepcopy(ch), cd, lins)                                            # donor C, host S, host KV
    rC = add_C(copy.deepcopy(ch), RC, lins)
    swSC = copy_C(copy.deepcopy(sw), cd, lins)                                           # donor S and C, host KV
    rSC = add_C(J.add_to_state(copy.deepcopy(ch), R, lins, None, 1.0), RC, lins)
    hh, hd = [it["hid_h"]], [it["hid_d"]]
    LG, DN = None, np.full((len(gaps), len(cn)), np.nan, np.float32)
    SC = np.full(len(gaps), np.nan, np.float32)
    chk = {"lam1": 0.0, "empty_hide": 0.0, "hid_vs_vis": 0.0, "noop_C": 0.0, "noop_SC": 0.0}

    def put(gi, name, lg, cc, ref):
        nonlocal LG
        v = readout(lg, it)
        if LG is None:
            LG = np.full((len(gaps), len(cn), len(v)), np.nan, np.float32)
        k = cn.index(name)
        LG[gi, k] = v
        if ref is not None:
            DN[gi, k] = J.state_diff(cc, ref, lins)

    for gi, g in enumerate(gaps):
        i2 = it["seg2"][g]
        # vis
        lg_vis, cc = K.run_seg2(m, ch, i2, [], None); put(gi, "vis_id", lg_vis, cc, None)
        lg_, cc_ = K.run_seg2(m, cd, i2, [], None); put(gi, "vis_dist", lg_, cc_, cc)
        if gi == 0:
            chk["empty_hide"] = float((K.run_seg2(m, ch, i2, [], None)[0] - lg_vis).abs().max())
            one = copy.deepcopy(ch); W.interpolate(one, cd, lins, "all", 1.0)
            chk["lam1"] = float((K.run_seg2(m, one, i2, [], None)[0] - lg_vis).abs().max())
            c1 = copy_C(copy.deepcopy(ch), ch, lins)
            chk["noop_C"] = float((K.run_seg2(m, c1, i2, [], None)[0] - lg_vis).abs().max())
            c2 = copy.deepcopy(ch); W.interpolate(c2, ch, lins, "all", 0.0); copy_C(c2, ch, lins)
            chk["noop_SC"] = float((K.run_seg2(m, c2, i2, [], None)[0] - lg_vis).abs().max())
        # hid
        lg, ref = K.run_seg2(m, ch, i2, hh, None); put(gi, "hid_id", lg, ref, None)
        chk["hid_vs_vis"] = max(chk["hid_vs_vis"], float((lg - lg_vis).abs().max()))
        for name, cache in (("sw", sw), ("rsw", rs), ("swC", swC), ("rC", rC), ("swSC", swSC), ("rSC", rSC)):
            lg_, cc_ = K.run_seg2(m, cache, i2, hh, None); put(gi, f"hid_{name}", lg_, cc_, ref)
        sc = float(np.clip(DN[gi, cn.index("hid_sw")] / max(DN[gi, cn.index("hid_rsw")], 1e-9), 0.25, 16.0)); SC[gi] = sc
        rm = J.add_to_state(copy.deepcopy(ch), R, lins, None, sc)
        lg_, cc_ = K.run_seg2(m, rm, i2, hh, None); put(gi, "hid_rswm", lg_, cc_, ref)
        lg_, cc_ = K.run_seg2(m, cd, i2, hd, None); put(gi, "hid_dist", lg_, cc_, ref)
    return LG, DN, SC, D0, DC0, chk
