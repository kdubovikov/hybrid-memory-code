"""ZJ4 (wave 37): does anything correct the state?  Core library: perturb the recurrent state S of every linear layer at position p, teacher-force the
host text for Tc tokens and track, per layer, the READ-SIDE state error  ||dS_t^T q_t||  against the passive (open-loop) product.  Registration:
[record ZJ4, not released].  Runs on CPU with the random mock models of hybridmem/arch.py (selftest: experiments/identities/passive_decay/selftest.py) and on the cluster.

Conventions (as hybridmem/kernels/gdn.py): state S [dk, dv] per head, S_t = a_t (I - b_t k_t k_t^T) S_{t-1} + b_t k_t v_t^T (b = 0 write erase absent in Mamba2: S_t = a_t S_{t-1} + k_t v_t^T
with k = dt * B), read o_t = S_t^T q_t.  q, k are L2-normalised and q is scaled by 1/sqrt(dk) (GDN; gdn.prep); Mamba2: q = C, k = dt B (mamba2.canon).

Rows of the pass-2 batch (one forward, all rows the same length T = p + Tc; the state of every linear layer after p tokens is written by a hook, bench `hooked(writes=)`):
  host    A_pre + A_cont, nothing written                                   (clean run, reference of the arms host-text rows)
  swap    A_pre + A_cont, S := S of donor row at p                          (state alone swapped; cache and conv are the host's)
  revc    B_pre + A_cont, S := S of host row at p                           (donor cache and conv, host state restored)
  full    B_pre + A_cont, nothing written                                   (state, conv, KV all donor's: the consistent swap; reference of revc)
  donor   B_pre + B_cont, nothing written                                   (the donor's own run; source of the swapped state)
  rand    A_pre + A_cont, S := S + R                                        (R: random, per head Frobenius-matched to the swap's dS_0 AND matched at the first read position)
  swap_p  as swap, in hybrids the output of every softmax layer at positions >= p is replaced by the host row's output (softmax-patched arm)
  rand_p  as rand with the same patch
  reset   as swap, plus S := S of the host row after p + RESET_AT tokens (positive control: a perfect correction at one instant)
Pairs (ref, arm) tracked: swap/host, rand/host, swap_p/host, rand_p/host, full/host, revc/full, reset/host.
"""
from __future__ import annotations
import contextlib
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
from hybridmem.kernels import gdn  # noqa: E402
from hybridmem.kernels import mamba2 as m2mod  # noqa: E402

RESET_AT = 32
WINDOWS = [(0, 1), (1, 4), (4, 8), (8, 16), (16, 32), (32, 64), (64, 128), (128, 256), (256, 512)]   # 0-based tau-1 slices: tau 1, 2-4, 5-8, 9-16, 17-32, 33-64, 65-128, 129-256, 257-512
W6, W8 = 5, 7                                                                                        # registered decisive windows: tau 33-64 and 129-256
METRICS = ["M2", "Mp2", "P2", "X", "E2", "G2", "MF2", "PF2", "GF2", "O2", "C2"]
# M2  ||dS^T q_ref||^2 (measured read-side error, reference query)   Mp2 same with the arm's own query     P2  passive (clean params) read-side error
# X   <dS^T q_ref, dP^T q_ref>   E2  ||(dS-dP)^T q_ref||^2   G2  gate-only product A_t ||dS_0^T q_ref||^2   MF2/PF2/GF2 Frobenius versions
# O2  ||o_arm - o_ref||^2 (kernel outputs, all effects)   C2  ||o_ref||^2          (all summed over heads in a head group, averaged over the window)
ROWS_FULL = ["host", "swap", "revc", "full", "donor", "rand", "swap_p", "rand_p", "reset"]
PAIRS_FULL = [("swap", "host"), ("rand", "host"), ("swap_p", "host"), ("rand_p", "host"), ("full", "host"), ("revc", "full"), ("reset", "host")]   # (arm, ref)
PAIR_NAMES = ["swap", "rand", "swap_p", "rand_p", "full", "cons_rev", "reset"]
NG = 3


class Model:
    """loaded model + architecture description.  hf: the HF / fla model, desc: arch.describe, family: hf_linear | hf_mamba2 | fla_delta ..."""
    def __init__(self, hf, desc, device):
        self.hf, self.desc, self.device = hf, desc, device
        self.family = desc.family
        self.kind = ["ssd" if k == "ssd" else ("delta" if k == "delta" else k) for k in desc.kind]
        self.Ls = [l for l, k in enumerate(self.kind) if k in ("delta", "ssd")]
        self.soft = [l for l, k in enumerate(self.kind) if k == "softmax"]
        self.hybrid = bool(self.soft)
        self.base = desc.base
        self.lm_w = hf.get_output_embeddings().weight
        self.rows = [r for r in ROWS_FULL if self.hybrid or r not in ("swap_p", "rand_p")]
        self.idx = {r: i for i, r in enumerate(self.rows)}
        self.pairs = [(PAIR_NAMES[i], a, r) for i, (a, r) in enumerate(PAIRS_FULL) if a in self.idx]   # (name, arm row, ref row)


def hooks(M, capture, writes):
    return m2mod.hooked(M.hf, capture=capture, writes=writes) if M.family == "hf_mamba2" else gdn.hooked(M.hf, capture=capture, writes=writes)


def prep_layer(kind, c):
    """captured layer -> fp32 dict q,k,v,g,b [R,H,T,*] (b None for ssd), o = kernel output without skip [R,H,T,dv]"""
    if kind == "delta":
        q, k, v, g, b = gdn.prep(*c["args"])
        return dict(q=q, k=k, v=v, g=g, b=b, o=c["o"].float().transpose(1, 2))
    q, k, v, g, D = m2mod.canon(c)
    x, out = c["x"].float(), c["out"].float()                     # [B,T,H,P]
    Dd = D.reshape(1, 1, -1, 1) if D.dim() == 1 else D[None, None]
    return dict(q=q, k=k, v=v, g=g, b=None, o=(out - Dd * x).transpose(1, 2))


def rand_perturb(Mdl, got1, Spre1, p, gen, tol=1e-3):
    """R per linear layer {l: [H,dk,dv]}: per head ||R||_F = ||dS_0||_F and ||R^T w|| = ||dS_0^T w|| where w = a_1 (I - b_1 k_1 k_1^T) q_1 is the vector that the first read
    position (tau = 1) sees the state through (passive first-step read error = ||dS_0^T w||).  dS_0 = S_donor - S_host at p (rows 1 and 0 of pass 1)."""
    out, chk = {}, 0.0
    for l in Mdl.Ls:
        cn = prep_layer(Mdl.kind[l], got1[l])
        q1, k1, g1 = cn["q"][0, :, p], cn["k"][0, :, p], cn["g"][0, :, p]
        w = q1 if cn["b"] is None else q1 - cn["b"][0, :, p, None] * k1 * (k1 * q1).sum(-1, keepdim=True)
        w = g1.exp()[:, None] * w
        dS0 = Spre1[l][1].float() - Spre1[l][0].float()
        wn = w.norm(dim=-1, keepdim=True)
        rw = torch.randn(w.shape, generator=gen, device=w.device)
        wh = torch.where(wn > 1e-20, w / wn.clamp_min(1e-30), rw / rw.norm(dim=-1, keepdim=True))   # a head whose first read vector underflows (decay ~ 0) gets a random unit read direction
        u0 = torch.einsum("hkv,hk->hv", dS0, wh)
        ru = u0.norm(dim=-1)
        dev = dS0.device
        u = torch.randn(u0.shape, generator=gen, device=dev)
        u = u / u.norm(dim=-1, keepdim=True) * ru[:, None]
        Z = torch.randn(dS0.shape, generator=gen, device=dev)
        Z = Z - wh[..., None] * torch.einsum("hk,hkv->hv", wh, Z)[:, None, :]
        fro2 = ((dS0 ** 2).sum((-1, -2)) - ru ** 2).clamp_min(0)
        Z = Z / Z.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-30) * fro2.sqrt()[:, None, None]
        R = wh[..., None] * u[:, None, :] + Z
        fn_ = dS0.norm(dim=(-1, -2))
        den1 = fn_.clamp_min(1e-6 * fn_.max().item() + 1e-30)          # heads with a negligible state difference (e.g. dead heads) are matched trivially: relative error vs the layer's scale
        den2 = ru.clamp_min(1e-6 * ru.max().item() + 1e-30)
        e1 = ((R.norm(dim=(-1, -2)) - fn_).abs() / den1).max().item()
        e2 = ((torch.einsum("hkv,hk->hv", R, wh).norm(dim=-1) - ru).abs() / den2).max().item()
        if not (e1 < tol and e2 < tol):
            hh = int(((R.norm(dim=(-1, -2)) - fn_).abs() / den1).argmax())
            raise AssertionError(f"layer {l} e1 {e1} e2 {e2} worst head {hh}: |dS0| {fn_[hh].item()} (max {fn_.max().item()}) ru {ru[hh].item()} |w| {wn[hh].item()} |R| {R[hh].norm().item()} nan {bool(torch.isnan(dS0).any())}")
        chk = max(chk, e1, e2)
        out[l] = R
    return out, chk


@torch.no_grad()
def replay_layer(kind, cn, Sstart, p, pairs, idx, resets=(), check=False):
    """Sequential fp32 replay of one layer for every row in the batch from the written start state, plus the passive error recursion for each pair.
    pairs: [(name, arm, ref)]; resets: [(row, from_row, after_tau)] (the replay applies the same state write as the hook).
    Returns buf [Tc, NM, P, H] (per head metrics, see METRICS), kernel-check dict."""
    dev = cn["q"].device
    ref = torch.tensor([idx[r] for _, _, r in pairs], device=dev)
    arm = torch.tensor([idx[a] for _, a, _ in pairs], device=dev)
    q = cn["q"][:, :, p:].permute(2, 0, 1, 3).contiguous()
    k = cn["k"][:, :, p:].permute(2, 0, 1, 3).contiguous()
    v = cn["v"][:, :, p:].permute(2, 0, 1, 3).contiguous()
    g = cn["g"][:, :, p:].permute(2, 0, 1).contiguous()
    b = None if cn["b"] is None else cn["b"][:, :, p:].permute(2, 0, 1).contiguous()
    Tc = q.shape[0]
    S = Sstart.float().clone()
    dP = S[arm] - S[ref]
    dS0 = dP.clone()
    P, H = dP.shape[0], dP.shape[1]
    A = torch.ones(P, H, device=dev)
    buf = torch.zeros(Tc, len(METRICS), P, H, device=dev)
    Sck = (S[ref] + dS0).clone() if check else None
    orep = torch.zeros(H, Tc, v.shape[-1], device=dev)
    h0 = idx["host"]
    spec, Tm = {}, None
    if check and b is not None:                                  # retention spectrum: singular values of the host run's transfer operator prod a_s (I - b_s k_s k_s^T), key side [H, dk, dk]
        Tm = torch.eye(k.shape[-1], device=dev).expand(H, -1, -1).clone()
    for t in range(Tc):
        a_t = g[t].exp()
        S = S * a_t[..., None, None]
        kt = k[t]
        if b is None:
            S = S + kt.unsqueeze(-1) * v[t].unsqueeze(-2)
        else:
            w = v[t] - torch.einsum("rhk,rhkv->rhv", kt, S)
            S = S + kt.unsqueeze(-1) * (b[t].unsqueeze(-1) * w).unsqueeze(-2)
        if check:
            Sck = Sck * a_t[ref][..., None, None]
            if b is None:
                Sck = Sck + kt[ref].unsqueeze(-1) * v[t][ref].unsqueeze(-2)
            else:
                wc = v[t][ref] - torch.einsum("phk,phkv->phv", kt[ref], Sck)
                Sck = Sck + kt[ref].unsqueeze(-1) * (b[t][ref].unsqueeze(-1) * wc).unsqueeze(-2)
        ar = a_t[ref]
        dP = dP * ar[..., None, None]
        if b is not None:
            kr = kt[ref]
            dP = dP - kr.unsqueeze(-1) * (b[t][ref].unsqueeze(-1) * torch.einsum("phk,phkv->phv", kr, dP)).unsqueeze(-2)
        A = A * ar
        dS = S[arm] - S[ref]
        qr, qa = q[t][ref], q[t][arm]
        dm = torch.einsum("phkv,phk->phv", dS, qr)
        mq = torch.einsum("phkv,phk->phv", dS, qa)
        dp = torch.einsum("phkv,phk->phv", dP, qr)
        dg = torch.einsum("phkv,phk->phv", dS0, qr) * A.unsqueeze(-1)
        e = dm - dp
        buf[t, 0] = (dm * dm).sum(-1)
        buf[t, 1] = (mq * mq).sum(-1)
        buf[t, 2] = (dp * dp).sum(-1)
        buf[t, 3] = (dm * dp).sum(-1)
        buf[t, 4] = (e * e).sum(-1)
        buf[t, 5] = (dg * dg).sum(-1)
        buf[t, 6] = (dS * dS).sum((-1, -2))
        buf[t, 7] = (dP * dP).sum((-1, -2))
        buf[t, 8] = A * A * (dS0 * dS0).sum((-1, -2))
        orep[:, t] = torch.einsum("hk,hkv->hv", q[t][h0], S[h0])
        if Tm is not None:
            kh = k[t][h0]
            Tm = a_t[h0][:, None, None] * (Tm - kh.unsqueeze(-1) * (b[t][h0][:, None, None] * torch.einsum("hk,hkj->hj", kh, Tm).unsqueeze(1)))
            if t + 1 in (64, 256, 512):
                spec[t + 1] = torch.linalg.svdvals(Tm)[:, :8].cpu().tolist()
        for row, frm, after in resets:
            if t + 1 == after:
                S[row] = S[frm].clone()
    ok = cn["o"][:, :, p:]                                              # [R,H,Tc,dv] kernel outputs
    buf[:, 9] = ((ok[arm] - ok[ref]) ** 2).sum(-1).permute(2, 0, 1)
    buf[:, 10] = (ok[ref] ** 2).sum(-1).permute(2, 0, 1)
    kc = dict(o_rel=((orep - ok[h0]).norm() / ok[h0].norm().clamp_min(1e-30)).item())
    if spec:
        kc["spectrum"] = spec
    if check:
        kc["passive_rel"] = ((Sck - S[ref]) - dP).abs().max().item() / max(S[ref].abs().max().item(), 1e-30)
    return buf, kc


def head_groups(g_host):
    """g_host [H, Tc]: group 0 = slowest third of the heads by mean log decay of the host run, 2 = fastest"""
    H = g_host.shape[0]
    order = torch.argsort(-g_host.mean(-1))                          # slowest (log decay closest to 0) first
    rank = torch.empty(H, dtype=torch.long, device=g_host.device)
    rank[order] = torch.arange(H, device=g_host.device)
    return (rank * NG) // H


def reduce_layer(buf, grp):
    """buf [Tc,NM,P,H] -> [NW, NG, NM, P]: mean over tau in the window of the head-group sums"""
    Tc, NM, P, H = buf.shape
    out = torch.zeros(len(WINDOWS), NG, NM, P, device=buf.device)
    for wi, (a, bb) in enumerate(WINDOWS):
        m = buf[a:min(bb, Tc)].mean(0)
        for gi in range(NG):
            out[wi, gi] = m[:, :, grp == gi].sum(-1)
    return out


def softmax_patch(M, patch_rows, host, p):
    """forward hooks on the softmax mixers: output rows `patch_rows` at positions >= p := the host row's output (same forward)"""
    hs = []

    def hook(mod, args, out):
        tup = isinstance(out, tuple)
        o = (out[0] if tup else out).clone()
        for r in patch_rows:
            o[r, p:] = o[host, p:]
        return (o, *out[1:]) if tup else o
    for l in M.soft:
        hs.append(M.desc.mixer[l].register_forward_hook(hook))
    return hs


@torch.no_grad()
def token_metrics(M, hs, ids, p, chunk=96):
    """per row, positions t = p .. T-2 (predict token t+1): nll, entropy, top1-top2 log-prob margin, KL(host || row).  hs [R,T,d] final-norm hidden states, ids [R,T]."""
    R, T, _ = hs.shape
    n = T - 1 - p
    host = M.idx["host"]
    nll, ent, mar, kl = (torch.zeros(R, n, device=hs.device) for _ in range(4))
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        lg = F.linear(hs[:, p + s:p + e].float(), M.lm_w.float())
        lp = torch.log_softmax(lg, -1)
        pr = lp.exp()
        tgt = ids[:, p + s + 1:p + e + 1]
        nll[:, s:e] = -lp.gather(-1, tgt[..., None])[..., 0]
        ent[:, s:e] = -(pr * lp).sum(-1)
        t2 = lp.topk(2, -1).values
        mar[:, s:e] = t2[..., 0] - t2[..., 1]
        kl[:, s:e] = (pr[host][None] * (lp[host][None] - lp)).sum(-1)
    return nll, ent, mar, kl


@torch.no_grad()
def run_pair(M, ids_a, ids_b, p, gen, nhid=8, check_layers=()):
    """one host/donor pair.  ids_a, ids_b: LongTensor [T] (T = p + Tc), the same length.  Returns dict of numpy arrays + checks."""
    dev = M.device
    T = ids_a.shape[0]
    Tc = T - p
    assert ids_b.shape[0] == T and Tc >= 64
    Ls = M.Ls
    # ------------------------------------------------------------ pass 1: states and first read vectors of host (A) and donor (B); build R
    Spre1, writes1 = {}, {}
    for l in Ls:
        def rec(S, l=l):
            Spre1[l] = S.detach().clone()
            return S
        writes1[l] = [(p, rec)]
    ids1 = torch.stack([ids_a, ids_b]).to(dev)
    with hooks(M, set(Ls), writes1) as got1:
        hs1 = M.base(input_ids=ids1, use_cache=False).last_hidden_state
    R, chk_rand = rand_perturb(M, got1, Spre1, p, gen)
    del got1
    # ------------------------------------------------------------ pass 2
    names = M.rows
    rows = {"host": ids_a, "swap": ids_a, "revc": torch.cat([ids_b[:p], ids_a[p:]]), "full": torch.cat([ids_b[:p], ids_a[p:]]), "donor": ids_b,
            "rand": ids_a, "swap_p": ids_a, "rand_p": ids_a, "reset": ids_a}
    ids2 = torch.stack([rows[n] for n in names]).to(dev)
    ix = M.idx
    swaps = [(ix["swap"], ix["donor"]), (ix["revc"], ix["host"]), (ix["reset"], ix["donor"])] + ([(ix["swap_p"], ix["donor"])] if M.hybrid else [])
    adds = [(ix["rand"], R)] + ([(ix["rand_p"], R)] if M.hybrid else [])
    Spre2, Sstart, writes2 = {}, {}, {}
    for l in Ls:
        def main(S, l=l):
            Spre2[l] = S.detach().clone()
            S2 = S.clone()
            for dst, src in swaps:
                S2[dst] = S[src]
            for dst, Rl in adds:
                S2[dst] = S[dst] + Rl[l]
            Sstart[l] = S2.detach().clone()
            return S2

        def reset(S, l=l):
            S2 = S.clone()
            S2[ix["reset"]] = S[ix["host"]]
            return S2
        writes2[l] = [(p, main), (p + RESET_AT, reset)]
    ph = softmax_patch(M, [ix["swap_p"], ix["rand_p"]], ix["host"], p) if M.hybrid else []
    try:
        with hooks(M, set(Ls), writes2) as got2:
            hs2 = M.base(input_ids=ids2, use_cache=False).last_hidden_state
    finally:
        for h in ph:
            h.remove()
    # ------------------------------------------------------------ identity / do-nothing checks (recorded; the driver asserts thresholds)
    scale = hs2[ix["host"]].abs().max().item()
    chk = dict(rand_match=chk_rand)
    pre_rows = [ix[r] for r in ("swap", "rand", "reset") + (("swap_p", "rand_p") if M.hybrid else ())]
    chk["prefix_same_a"] = max((hs2[r, :p] - hs2[ix["host"], :p]).abs().max().item() for r in pre_rows) / scale
    chk["prefix_same_b"] = max((hs2[ix["revc"], :p] - hs2[ix["donor"], :p]).abs().max().item(),
                               (hs2[ix["full"], :p] - hs2[ix["donor"], :p]).abs().max().item()) / scale
    chk["pass1_vs_pass2_host"] = (hs1[0] - hs2[ix["host"]]).abs().max().item() / scale
    chk["state_pre_equal"] = max((Spre2[l][ix["swap"]] - Spre2[l][ix["host"]]).abs().max().item() / max(Spre2[l][ix["host"]].abs().max().item(), 1e-30) for l in Ls)
    if M.hybrid:
        chk["patch_effective"] = (hs2[ix["swap_p"], p:] - hs2[ix["swap"], p:]).abs().max().item() / scale
    # ------------------------------------------------------------ replay per layer
    win = np.zeros((len(Ls), len(WINDOWS), NG, len(METRICS), len(M.pairs)), np.float32)
    kcs = []
    resets = [(ix["reset"], ix["host"], RESET_AT)]
    for li, l in enumerate(Ls):
        cn = prep_layer(M.kind[l], got2[l])
        buf, kc = replay_layer(M.kind[l], cn, Sstart[l], p, M.pairs, ix, resets=resets, check=(l in check_layers))
        grp = head_groups(cn["g"][ix["host"], :, p:])
        win[li] = reduce_layer(buf, grp).cpu().numpy()
        kcs.append(dict(layer=l, **kc))
        del cn, buf
    chk["replay_vs_kernel_o_max"] = max(k["o_rel"] for k in kcs)
    pr = [k["passive_rel"] for k in kcs if k.get("passive_rel") is not None]
    chk["passive_identity_max"] = max(pr) if pr else None
    del got2
    nll, ent, mar, kl = token_metrics(M, hs2, ids2, p)
    hid = hs2[[ix["host"], ix["swap"], ix["full"], ix["rand"]], p:p + nhid].half().cpu().numpy()
    return dict(win=win, nll=nll.cpu().numpy(), ent=ent.cpu().numpy(), mar=mar.cpu().numpy(), kl=kl.cpu().numpy(), hid=hid, checks=chk, kcheck=kcs)
