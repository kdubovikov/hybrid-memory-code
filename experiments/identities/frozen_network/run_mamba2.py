"""pub41 ZN3 (wave 41, audit E3) Mamba2 analogue: is the multiplicative output gate (the gated RMSNorm's silu(z)) the nonlinearity of the joint block read in Mamba2, or only a route?  Registration: [record ZN3, not released].  Cluster only.
Setup = ZM2's ([record ZM2, not released], pub40_zm2_{data,main}.py): AntonV/mamba2-1.3b-hf (48 recurrent layers, no MLP), fp32, TF32 off, batch 1; a unit is a host and a donor token sequence that end in the same
token; both prefixes (all but the last token) are run once, then for every arm the host cache is copied, the recurrent state S of a layer set := S_host + lam (S_donor - S_host) and the last token is fed (a single-token
read; S only: the conv windows stay the host's).  Variables: lang (demonstrated language, ZM2's 128 units per draw: topics 0-3 = d1, 4-7 = d2, 8 = pilot; block b2 = layers 16-31, ZM2's locus block for Mamba2 language)
and fact (keyed lookup control, ZM2's ZJ3 / ZK4 items, 32 per draw; block b3 = layers 32-47, ZM2's registered late block).  Arms: host, host_rep (S := own S, no-op), J (the block at lam 1), Jh (0.5), Jq (0.25), Jd (1/16),
one single layer of the block at lam 1 (16 arms), donor_own (the donor sequence's own last-token read).  Conditions: N0 live; GL = the gated norm's gate activation silu(z) of EVERY mixer linearised about the host's z
(silu(z_h) + silu'(z_h)(z - z_h), z live; the product with the scan output stays live; the RMS normalisation stays live); GLm = the same about the half-dose joint swap Jh's z (record = the live Jh run).
Identity: replays and hooked-vs-unhooked, asserted after the arrays are saved.  Cells are NOT fresh at N0 (ZM2 scored d1 / d2 for N0 block effects; the GL operation is new); the nine topics are all there are."""
import argparse, copy, gc, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import late_block_swap_units as D
from hybridmem import late_block_swap as ZMM
from hybridmem import language_classes as CLS
from hybridmem import state_interpolation as W
import torch.nn.functional as F

DOSE = {"Jd": 1.0 / 16, "Jq": 0.25, "Jh": 0.5, "J": 1.0}


class MG:
    mode = None      # None | 'rec' | 'rep'
    lin = False
    rec = {}
    n = 0            # number of hooked gated norms that fired in the last forward


def dsilu(z):
    s = torch.sigmoid(z)
    return s * (1.0 + z * (1.0 - s))


def install_norm_hooks(m):
    """wrap every Mamba2 mixer's gated RMSNorm for single-token forwards: record z (rec) / linearise silu(z) about the recorded z (rep with MG.lin)"""
    n = 0
    for name, mod in m.named_modules():
        if type(mod).__name__ != "Mamba2Mixer":
            continue
        norm, l = mod.norm, mod.layer_idx
        f0 = norm.forward

        def fwd(hidden_states, gate=None, norm=norm, f0=f0, l=l):
            if MG.mode is None or gate is None or hidden_states.shape[1] != 1:
                return f0(hidden_states, gate)
            MG.n += 1
            z = gate.to(torch.float32)
            if MG.mode == "rec":
                MG.rec[l] = z.clone()
                return f0(hidden_states, gate)
            if not MG.lin:
                return f0(hidden_states, gate)
            zh = MG.rec[l]
            s = F.silu(zh) + dsilu(zh) * (z - zh)
            dt = hidden_states.dtype
            h = hidden_states.to(torch.float32) * s
            h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + norm.variance_epsilon)
            return norm.weight * h.to(dt)
        norm.forward = fwd
        n += 1
    return n


def feed1(m, tid, cache):
    with torch.no_grad():
        lg, _ = W.feed(m, tid, cache)
    return lg[0].float()


def run_unit(m, u, lins, block, IDX):
    host, donor = u["host"], u["donor"]
    dev = "cuda"
    th, td = torch.tensor([host[:-1]], device=dev), torch.tensor([donor[:-1]], device=dev)
    lh, ld = torch.tensor([[host[-1]]], device=dev), torch.tensor([[donor[-1]]], device=dev)
    with torch.no_grad():
        ch = W.feed(m, th)[1]
        cd = W.feed(m, td)[1]
    Sh = {l: W.get_S(ch, l).float().clone() for l in lins}
    Sd = {l: W.get_S(cd, l).float().clone() for l in lins}
    SPEC = {"host": ((), 0.0), "host_rep": ((), 0.0)}
    for k, v in DOSE.items():
        SPEC[k] = (tuple(block), v)
    for i, l in enumerate(block):
        SPEC[f"s{i + 1}"] = ((l,), 1.0)
    SING = [f"s{i + 1}" for i in range(len(block))]
    res = {}

    def one(name, layers, lam):
        c = copy.deepcopy(ch)
        for l in layers:
            new = Sd[l].clone() if lam == 1.0 else Sh[l] + lam * (Sd[l] - Sh[l])
            W.set_S(c, l, new.to(W.get_S(c, l).dtype))
        MG.n = 0
        lg = feed1(m, lh, c)
        return ZMM.raw_readout(u, lg, IDX, None)

    MG.mode = None
    for n, (layers, lam) in SPEC.items():
        res[f"N0|{n}"] = one(n, layers, lam)
    res["N0|donor_own"] = ZMM.raw_readout(u, feed1(m, ld, copy.deepcopy(cd)), IDX, None)
    fired = {}
    # GL: record the host's z, linearise about it
    MG.rec, MG.lin, MG.mode = {}, False, "rec"
    res["GL|host"] = one("host", (), 0.0)
    nrec = MG.n
    MG.mode, MG.lin = "rep", True
    for n, (layers, lam) in SPEC.items():
        if n == "host":
            continue
        res[f"GL|{n}"] = one(n, layers, lam)
        fired["GL|" + n] = MG.n
    # GLm: record the live Jh run, linearise about it
    MG.rec, MG.lin, MG.mode = {}, False, "rec"
    res["GLm|Jh"] = one("Jh", *SPEC["Jh"])
    MG.mode, MG.lin = "rep", True
    for n, (layers, lam) in SPEC.items():
        if n in ("Jh", "host_rep"):
            continue
        res[f"GLm|{n}"] = one(n, layers, lam)
    res["GLm|Jh_rep"] = one("Jh_rep", *SPEC["Jh"])
    MG.mode, MG.lin = None, False
    return res, dict(n_rec=nrec, n_fired_min=min(fired.values()), n_fired_max=max(fired.values()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["pilot", "main"])
    ap.add_argument("--draw", default="d1", choices=["d1", "d2"])
    ap.add_argument("--vars", default="lang,fact")
    ap.add_argument("--nmax", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    t0 = time.time()
    log = lambda s: print(f"[zn3 mamba {a.mode}/{a.draw} {time.time() - t0:.0f}s] {s}", flush=True)   # noqa: E731
    m, tok, lins, pure = ZMM.load("mamba")
    nh = install_norm_hooks(m)
    th = [tuple(int(x) for x in b) for b in np.array_split(np.array(lins), 3)]
    BLOCK = {"lang": th[1], "fact": th[2]}
    log(f"loaded mamba2: {len(lins)} recurrent layers, gated-norm hooks {nh}, blocks b2 {th[1][0]}-{th[1][-1]}, b3 {th[2][0]}-{th[2][-1]}, GPU {torch.cuda.get_device_name(0)}")
    assert nh == len(lins), (nh, len(lins))
    CL = CLS.build(tok)
    IDX = CLS.to_tensors(CL, "cuda")
    which = "pilot" if a.mode == "pilot" else a.draw
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    R = {"tag": "mamba", "model": "AntonV/mamba2-1.3b-hf", "mode": a.mode, "draw": which, "lins": lins, "blocks": {k: list(v) for k, v in BLOCK.items()}, "vars": {}, "dose": DOSE}
    for v in a.vars.split(","):
        units = D.BUILD[v](which, tok)
        if a.nmax:
            units = units[: a.nmax]
        log(f"{v}: {len(units)} units, block {BLOCK[v][0]}-{BLOCK[v][-1]}")
        recs = []
        chk = dict(N0_hostrep=0.0, GL_hostrep=0.0, GL_host_vs_N0=0.0, GLm_Jhrep=0.0, GLm_Jh_vs_N0=0.0, n_fired_min=10 ** 9, n_fired_max=0, n_rec=0)
        for j, u in enumerate(units):
            res, fi = run_unit(m, u, lins, BLOCK[v], IDX)
            dif = lambda x, y: float(np.abs(np.array(res[x]) - np.array(res[y])).max())    # noqa: E731
            chk["N0_hostrep"] = max(chk["N0_hostrep"], dif("N0|host_rep", "N0|host"))
            chk["GL_hostrep"] = max(chk["GL_hostrep"], dif("GL|host_rep", "GL|host"))
            chk["GL_host_vs_N0"] = max(chk["GL_host_vs_N0"], dif("GL|host", "N0|host"))
            chk["GLm_Jhrep"] = max(chk["GLm_Jhrep"], dif("GLm|Jh_rep", "GLm|Jh"))
            chk["GLm_Jh_vs_N0"] = max(chk["GLm_Jh_vs_N0"], dif("GLm|Jh", "N0|Jh"))
            chk["n_fired_min"], chk["n_fired_max"], chk["n_rec"] = min(chk["n_fired_min"], fi["n_fired_min"]), max(chk["n_fired_max"], fi["n_fired_max"]), fi["n_rec"]
            meta = {k: u[k] for k in u if k not in ("host", "donor")}
            recs.append(dict(meta=meta, raw=res))
            if j % 16 == 0:
                log(f"{v} unit {j}/{len(units)}")
        R["vars"][v] = {"units": recs, "checks": chk}
        out.write_text(json.dumps(R))
        log(f"{v} done; checks {chk}")
    R["t_total_s"] = time.time() - t0
    out.write_text(json.dumps(R))
    log("done")
    del m
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
