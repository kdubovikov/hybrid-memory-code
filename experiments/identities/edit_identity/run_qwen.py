"""ZJ5 driver (cluster only): validate the exact linear-attention formulas on Qwen3.5-4B (fp32, TF32 off, fla kernels or the HF torch kernels via --kernels).  Registration: [record ZJ5, not released].
Part i  (single-layer state edits, language setup of ZH1 and list neutral-window setup of ZI2, visible reply): per prompt one tail chunk of 24 tokens [token fed at the swap point + 23 greedy host tokens] is run for
        149 rows that share the host cache at the swap point and differ by ONE state edit of ONE layer (swap eps in {1, .1, .5}, norm-matched random, rescale x2 / x0.5), the unedited host, a null edit, and 3 all-layer swaps.
        Closed forms (hybridmem.delta_rule_algebra) are compared with the kernel outputs, an exact fp32 replay, the module outputs (gated norm + out_proj) and the final margin.
Part ii (effective attention vs token deletion): full-sequence no-cache forwards of the host sequence; per layer in L2 the closed-form scores of every earlier token are compared with the actual effect
        of deleting that token's write (beta -> 0) from that layer's memory, on the layer's read and on the first-free-token margin.
usage: experiments/identities/edit_identity/run_qwen.py --draw pilot|d1|d2 --parts i,ii --out DIR [--kernels fla|torch]"""
from hybridmem import paths
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
from hybridmem import editor_hooks as W
from hybridmem import delta_rule_algebra as L
Z = W.Z
QM = Z.QM

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--draw", required=True, choices=["pilot", "d1", "d2"])
ap.add_argument("--parts", default="i,ii")
ap.add_argument("--out", required=True)
ap.add_argument("--kernels", default="fla", choices=["fla", "torch"])
ap.add_argument("--dirs", default="fr2de,de2fr")
ap.add_argument("--nq", type=int, default=16, help="language queries per direction")
ap.add_argument("--nctx", type=int, default=2, help="language contexts alternated over the queries (one context per query)")
ap.add_argument("--nlist", type=int, default=8, help="list prompts built per condition")
ap.add_argument("--nii", type=int, default=16, help="prompts per setup for part ii")
ap.add_argument("--ntail", type=int, default=24)
ap.add_argument("--chunk", type=int, default=75, help="rows per sub-batch in part i")
ap.add_argument("--layers2", default="1,9,17,25")
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--sep_idx", type=int, default=2)
ap.add_argument("--setups", default="lang,list")
a = ap.parse_args()
PARTS = a.parts.split(",")
K, NT = a.k, a.ntail
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
t0 = time.time()
W.install(a.kernels)
m, tok = Z.load(a.model)
lin = Z.lin_modules(m)
LS = sorted(lin)
NL = len(LS)
L2 = [int(x) for x in a.layers2.split(",")]
assert all(l in lin for l in L2)
L.install(QM, lin)
dev = "cuda"
EOS = tok.convert_tokens_to_ids("<|im_end|>")
WLM = m.get_output_embeddings().weight.float()
FN = [mod for n, mod in m.named_modules() if n.endswith("norm") and "layers" not in n and type(mod).__name__.endswith("RMSNorm")][-1]
print("loaded", a.model, "lin", NL, "final norm", [n for n, mod in m.named_modules() if mod is FN], type(FN).__name__, "kernels", a.kernels, torch.cuda.get_device_name(0), "sec", round(time.time() - t0), flush=True)
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
SEED = {"pilot": 37500, "d1": 37510, "d2": 37520}[a.draw]
H, DK, DV = 32, 128, 128
VARS = [("swap", 1.0), ("swap", 0.1), ("swap", 0.5), ("rand", 1.0), ("scale", 2.0), ("scale", 0.5)]
NV = len(VARS)
JOINT = (1.0, 0.5, 0.1)

# ------------------------------------------------------------------------------------------------------------ hooks that stay installed
ST = {"on": False, "rows": {}, "y": {}, "x0": {}, "fn": None, "fn_in0": None}


def _lin_hook(l):
    def pre(mod, args, kw):
        if ST["on"] and ST.get("x_layers", None) is not None and l in ST["x_layers"]:
            x = args[0] if args else kw["hidden_states"]
            ST["x0"][l] = x[0].detach().clone()

    def post(mod, args, kw, o):
        if ST["on"] and ST.get("y_layers", None) is not None and l in ST["y_layers"]:
            rows = ST["rows"].get(l)
            ST["y"][l] = (o[0].detach().clone(), None if rows is None else o[rows].detach().clone())
    return pre, post


for l_, mod_ in lin.items():
    pre_, post_ = _lin_hook(l_)
    mod_.register_forward_pre_hook(pre_, with_kwargs=True)
    mod_.register_forward_hook(post_, with_kwargs=True)


def _fn_pre(mod, args):
    if ST["on"]:
        ST["fn_in0"] = args[0][0, 0].detach().clone()


def _fn_post(mod, args, o):
    if ST["on"]:
        ST["fn"] = o[:, 0].detach().clone()


FN.register_forward_pre_hook(_fn_pre)
FN.register_forward_hook(_fn_post)


def S_of(cache, l):
    return Z.get_S(cache, l)


# ------------------------------------------------------------------------------------------------------------ part i core
def edit_study(cacheH, Sh, Sd, tail, d_tok, h_tok, gen):
    """cacheH: host cache at the swap point (batch 1); Sh, Sd: lists (one per linear layer) of [1,H,dk,dv] host / donor states at the swap point; tail [NT] token ids."""
    n = tail.shape[0]
    dS = {}
    for vi, (kind, par) in enumerate(VARS):                                         # per (variant, layer) edit tensors [H,dk,dv]
        for li in range(NL):
            D = (Sd[li][0] - Sh[li][0]).float()
            if kind == "swap":
                x = par * D
            elif kind == "scale":
                x = (par - 1.0) * Sh[li][0].float()
            else:
                Zr = torch.randn(D.shape, generator=gen, device=dev)
                x = Zr / Zr.norm(dim=(-1, -2), keepdim=True).clamp_min(1e-30) * D.norm(dim=(-1, -2), keepdim=True)
            dS[(vi, li)] = x
    # rows: 0 host, 1 null@layer LS[12], 2 + li*NV + vi single-layer variants, then joint rows
    spec = [("host", None, None), ("null", None, 12)]
    for li in range(NL):
        for vi in range(NV):
            spec.append(("var", vi, li))
    for j, e in enumerate(JOINT):
        spec.append(("joint", j, None))
    nrow = len(spec)
    wdiff = WLM[d_tok] - WLM[h_tok]
    res = {k: np.full((NV, NL), np.nan, np.float32) for k in ("e_alg", "e_ker", "e_kabs", "rel_edit", "e_y", "dm", "dm_dir", "dm_dir_act")}
    res["e_kabs_t"] = np.full((NV, NL, n), np.nan, np.float32)
    for k in ("par", "idn", "ypar"):
        res[k] = np.full(NL, np.nan, np.float32)
    hs = {k: np.full((NL, H), np.nan, np.float32) for k in ("rho", "cosr", "cr", "lam_ang", "rho_o", "rms2")}
    hk = {k: np.full((2, NL, H), np.nan, np.float32) for k in ("cos_k", "rel_k", "cos_pre_k")}
    nullmax = [0.0]
    dmrow, m_host = {}, [None]
    ids_tail = tail[None]
    done_rows = 1                                                                      # row 0 (host) is in every sub-batch
    order = list(range(1, nrow))
    for s0 in range(0, len(order), a.chunk):
        rows = [0] + order[s0:s0 + a.chunk]
        B = len(rows)
        cache = W.expand_cache(copy.deepcopy(cacheH), B)
        rows_l, rowpos = {}, {}
        for r, sp in enumerate(rows):
            kind, x, y = spec[sp]
            if kind == "var":
                S_of(cache, LS[y])[r] += dS[(x, y)]
                rows_l.setdefault(LS[y], []).append(r); rowpos[(LS[y], r)] = x
            elif kind == "null":
                S_of(cache, LS[y])[r] += 0.0
                rows_l.setdefault(LS[y], []).append(r); rowpos[(LS[y], r)] = None
            elif kind == "joint":
                for li in range(NL):
                    S_of(cache, LS[li])[r] += JOINT[x] * (Sd[li][0] - Sh[li][0]).float()
        cap = {}
        null_r = [r for r, sp in enumerate(rows) if spec[sp][0] == "null"]

        def cb(l, query, key, value, kw, S0, o_out, rows_l=rows_l, cap=cap, B=B, null_r=null_r):
            o = o_out[0]
            rl = rows_l.get(l, [])
            d = dict(q=query[0].detach().clone(), k=key[0].detach().clone(), v=value[0].detach().clone(), g=kw["g"][0].detach().clone(), be=kw["beta"][0].detach().clone(),
                     S0=S0[0].detach().clone(), o0=o[0].detach().clone(), orows=o[rl].detach().clone() if rl else None)
            if rl:
                idn = 0.0
                for nm, x in (("q", query), ("k", key), ("v", value)):
                    idn = max(idn, ((x[rl] - x[0:1]).abs().max() / x[0].abs().max().clamp_min(1e-30)).item())
                for nm, x in (("g", kw["g"]), ("b", kw["beta"])):
                    idn = max(idn, ((x[rl] - x[0:1]).abs().max() / x[0].abs().max().clamp_min(1e-30)).item())
                d["idn"] = idn
            if null_r:
                nullmax[0] = max(nullmax[0], ((o[null_r[0]] - o[0]).abs().max() / o[0].abs().max().clamp_min(1e-30)).item())
            cap[l] = d
        L.KW.cb, L.KW.want_s0 = cb, True
        ST.update(on=True, rows=rows_l, y={}, x0={}, x_layers=set(LS), y_layers=set(LS), fn=None, fn_in0=None)
        try:
            m(input_ids=ids_tail.expand(B, -1), past_key_values=cache, use_cache=True, logits_to_keep=1)
        finally:
            L.KW.cb, L.KW.want_s0 = None, False
            ST["on"] = False
        mr = ST["fn"] @ wdiff                                                           # [B] margin at tail position 0 (host row of THIS sub-batch is the reference)
        for r, sp in enumerate(rows):
            dmrow[sp] = (mr[r] - mr[0]).item()
        if m_host[0] is None:
            m_host[0] = mr[0].item()
        h_pre0 = ST["fn_in0"]
        fn0 = FN(h_pre0[None, None])[0, 0]
        for li, l in enumerate(LS):
            c = cap[l]
            q, k, al, be = L.prep(c["q"], c["k"], c["g"], c["be"])
            v = c["v"].float()
            o0 = c["o0"].float()
            rep0 = L.replay(q, k, v, al, be, c["S0"][None].float())[0]
            res["par"][li] = ((rep0 - o0).norm() / o0.norm().clamp_min(1e-30)).item()
            rl = rows_l.get(l, [])
            if not rl:
                continue
            res["idn"][li] = c["idn"] if not np.isfinite(res["idn"][li]) else max(res["idn"][li], c["idn"])
            Qt = L.adjoint_tail(q, k, al, be)
            vis = [rowpos[(l, r)] for r in rl]                                          # variant index per row (None for the null row)
            dSl = torch.stack([dS[(vi, li)] if vi is not None else torch.zeros_like(dS[(0, li)]) for vi in vis])
            d_pred = torch.einsum("rhkv,thk->rthv", dSl, Qt)
            rep_e = L.replay(q, k, v, al, be, c["S0"][None].float() + dSl)
            d_rep = rep_e - rep0[None]
            d_act = c["orows"].float() - o0[None]
            x0 = ST["x0"][l]
            mod = lin[l]
            z0 = mod.in_proj_z(x0).reshape(n, H, DV)
            wn, ep = mod.norm.weight, mod.norm.variance_epsilon
            y_host = mod.out_proj(L.gnorm(o0, z0, wn, ep).reshape(n, -1))
            res["ypar"][li] = ((y_host - ST["y"][l][0]).norm() / ST["y"][l][0].norm().clamp_min(1e-30)).item()
            y_pred = mod.out_proj(L.gnorm(o0[None] + d_pred, z0[None], wn, ep).reshape(len(rl), n, -1)) - y_host[None]
            y_act = ST["y"][l][1].float() - ST["y"][l][0].float()[None]
            for j, (r, vi) in enumerate(zip(rl, vis)):
                if vi is None:
                    continue
                res["e_alg"][vi, li] = ((d_rep[j] - d_pred[j]).norm() / d_rep[j].norm().clamp_min(1e-30)).item()
                res["e_ker"][vi, li] = ((d_act[j] - d_pred[j]).norm() / d_act[j].norm().clamp_min(1e-30)).item()
                res["e_kabs"][vi, li] = ((d_act[j] - d_pred[j]).norm() / o0.norm().clamp_min(1e-30)).item()
                res["rel_edit"][vi, li] = (d_act[j].norm() / o0.norm().clamp_min(1e-30)).item()
                res["e_y"][vi, li] = ((y_act[j] - y_pred[j]).norm() / ST["y"][l][0].norm().clamp_min(1e-30)).item()
                res["e_kabs_t"][vi, li] = ((d_act[j] - d_pred[j]).flatten(1).norm(dim=1) / o0.flatten(1).norm(dim=1).clamp_min(1e-30)).cpu().numpy()
                res["dm_dir"][vi, li] = (wdiff @ (FN((h_pre0 + y_pred[j, 0])[None, None])[0, 0] - fn0)).item()
                res["dm_dir_act"][vi, li] = (wdiff @ (FN((h_pre0 + y_act[j, 0])[None, None])[0, 0] - fn0)).item()
                if vi == 0:                                                              # head-level read geometry at tail position 0 for the full swap
                    c0 = (be[0] * (k[0] * q[0]).sum(-1))[:, None] * v[0]
                    sh = rep0[0] - c0
                    dlt = d_pred[j, 0]
                    sd = sh + dlt
                    oh, od = rep0[0], rep0[0] + dlt
                    u = oh / oh.norm(dim=-1, keepdim=True).clamp_min(1e-30) - od / od.norm(dim=-1, keepdim=True).clamp_min(1e-30)
                    den = (dlt * u).sum(-1)
                    hs["rho"][li] = (sd.norm(dim=-1) / sh.norm(dim=-1).clamp_min(1e-30)).cpu().numpy()
                    hs["cosr"][li] = F.cosine_similarity(sh, sd, dim=-1).cpu().numpy()
                    hs["cr"][li] = (c0.norm(dim=-1) / sh.norm(dim=-1).clamp_min(1e-30)).cpu().numpy()
                    hs["lam_ang"][li] = torch.where(den.abs() > 1e-12, -(oh * u).sum(-1) / den, torch.full_like(den, float("nan"))).cpu().numpy()
                    hs["rho_o"][li] = (od.norm(dim=-1) / oh.norm(dim=-1).clamp_min(1e-30)).cpu().numpy()
                    hs["rms2"][li] = (oh.pow(2).mean(-1) / L.EPS).cpu().numpy()
                if VARS[vi][0] == "scale":
                    ki = 0 if VARS[vi][1] == 2.0 else 1
                    ok_ = c["orows"][j, 0].float()
                    y1 = L.gnorm(o0[0], z0[0], wn, ep)
                    yk = L.gnorm(ok_, z0[0], wn, ep)
                    hk["cos_k"][ki, li] = F.cosine_similarity(y1, yk, dim=-1).cpu().numpy()
                    hk["rel_k"][ki, li] = ((yk - y1).norm(dim=-1) / y1.norm(dim=-1).clamp_min(1e-30)).cpu().numpy()
                    hk["cos_pre_k"][ki, li] = F.cosine_similarity(o0[0], ok_, dim=-1).cpu().numpy()
        del cache, cap
        torch.cuda.empty_cache()
    for li in range(NL):
        for vi in range(NV):
            res["dm"][vi, li] = dmrow[2 + li * NV + vi]
    out_r = {k: v for k, v in res.items()}
    out_r.update({"rho": hs["rho"], "cosr": hs["cosr"], "cr": hs["cr"], "lam_ang": hs["lam_ang"], "rho_o": hs["rho_o"], "rms2": hs["rms2"]})
    out_r.update({k: v for k, v in hk.items()})
    out_r["dm_joint"] = np.array([dmrow[2 + NL * NV + j] for j in range(len(JOINT))], np.float32)
    out_r["m_host"] = np.float32(m_host[0])
    out_r["null_o"] = np.float32(nullmax[0])
    out_r["null_dm"] = np.float32(dmrow[1])
    return out_r


# ------------------------------------------------------------------------------------------------------------ part ii core
def del_study(ids_h, ids_d, d_tok_hint, uid):
    """ids_h / ids_d: LongTensor [T] host / donor sequences (read at the last position).  Returns dict of arrays per layer in L2."""
    T = ids_h.shape[0]
    ts = T - 1
    rng = np.random.default_rng(37530 + uid)
    lg_d = m(input_ids=ids_d[None].to(dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    d_tok = int(lg_d.argmax())
    capH = {}

    def cbH(l, query, key, value, kw, S0, o_out):
        if l in L2:
            capH[l] = dict(q=query[0].clone(), k=key[0].clone(), v=value[0].clone(), g=kw["g"][0].clone(), be=kw["beta"][0].clone(), o=o_out[0][0].clone())
    L.KW.cb, L.KW.want_s0 = cbH, False
    lg_h = m(input_ids=ids_h[None].to(dev), use_cache=False, logits_to_keep=1).logits[0, -1].float()
    L.KW.cb = None
    h_tok = int(lg_h.argmax())
    rec = dict(d_tok=d_tok, h_tok=h_tok, T=T, valid=d_tok != h_tok)
    if not rec["valid"]:
        return rec, None
    pool = np.arange(ts)
    rand = rng.choice(pool, size=min(24, ts), replace=False)
    outp = {}
    for l in L2:
        c = capH[l]
        q, k, al, be = L.prep(c["q"], c["k"], c["g"], c["be"])
        v = c["v"].float()
        qu = L.unit(c["q"].float())
        _, U = L.replay(q, k, v, al, be, torch.zeros(1, H, DK, DV, device=dev), keep_u=True)
        U = U[0]                                                                       # [T,H,dv] net writes
        kq = L.read_row(q, k, al, be, ts)                                              # [T,H]
        G = L.decay_to_read(al, ts)
        oh = c["o"][ts].float()                                                        # host read [H,dv]
        A1 = L.eff((be[:ts, :, None] * kq[:ts, :, None]) * v[:ts], oh)
        dpred = -U[:ts] * kq[:ts, :, None]                                             # deletion effect on the read, closed form
        A3 = L.eff(dpred, oh)
        B1 = L.eff_s((qu[ts][None] * k[:ts]).sum(-1), oh)
        B2 = L.eff_s(G[:ts], oh)
        B3 = L.eff_s(be[:ts] * G[:ts] * (q[ts][None] * k[:ts]).sum(-1), oh)
        sc = torch.stack([A1, A3, B1, B2, B3])                                         # [5,ts]
        extra = []
        for s in range(5):
            extra += sc[s].topk(min(8, ts)).indices.cpu().tolist()
        E = list(dict.fromkeys(list(rand.tolist()) + extra))
        isr = np.array([e in set(rand.tolist()) for e in E])
        Ei = torch.tensor(E, device=dev)
        B = len(E) + 1
        ids_b = ids_h[None].to(dev).expand(B, -1)
        cap = {}

        def pre(layer, kw, l=l, Ei=Ei, B=B):
            if layer != l:
                return kw
            kw = dict(kw)
            b = kw["beta"].clone()
            b[torch.arange(1, B, device=dev), Ei] = 0.0
            kw["beta"] = b
            return kw

        def cb(layer, query, key, value, kw, S0, o_out, l=l, cap=cap):
            if layer == l:
                cap["o"] = o_out[0][:, -1].detach().clone()
        L.KW.pre, L.KW.cb, L.KW.want_s0 = pre, cb, False
        try:
            lg = m(input_ids=ids_b, use_cache=False, logits_to_keep=1).logits[:, -1].float()
        finally:
            L.KW.pre, L.KW.cb = None, None
        mm = lg[:, d_tok] - lg[:, h_tok]
        dm = (mm[1:] - mm[0]).cpu().numpy()
        do_act = cap["o"][1:].float() - cap["o"][0:1].float()                          # [E,H,dv]
        act_eff = L.eff(do_act, oh).cpu().numpy()
        dp = dpred[Ei]
        e_del = ((do_act - dp).flatten(1).norm(dim=1) / do_act.flatten(1).norm(dim=1).clamp_min(1e-30)).cpu().numpy()
        e_del_abs = ((do_act - dp).flatten(1).norm(dim=1) / oh.norm()).cpu().numpy()
        outp[l] = dict(pos=np.array(E), isr=isr, sc=sc[:, Ei].cpu().numpy(), dm=dm, act_eff=act_eff, e_del=e_del, e_del_abs=e_del_abs, m_host=float(mm[0]),
                       a_abs=float((be[:ts] * kq[:ts]).abs().sum()))
        del cap, lg
        torch.cuda.empty_cache()
    return rec, outp


# ------------------------------------------------------------------------------------------------------------ rows: language
SH = paths.DATA / "shared_prompts"
R = {"draw": a.draw, "model": a.model, "kernels": a.kernels, "args": vars(a), "i": {}, "ii": {}}
STORE_I = {}     # tag -> list of per-prompt dicts
STORE_II = {}
META_I, META_II = {}, {}


def save():
    for tag, lst in STORE_I.items():
        if lst:
            np.savez_compressed(out / f"{a.draw}_i_{tag}.npz", **{k: np.stack([np.asarray(r[k]) for r in lst]) for k in lst[0]})
    for tag, lst in STORE_II.items():
        if lst:
            flat = {}
            for pi, r in enumerate(lst):
                for l, d in r.items():
                    for k, v in d.items():
                        flat[f"p{pi}_L{l}_{k}"] = np.asarray(v)
            np.savez_compressed(out / f"{a.draw}_ii_{tag}.npz", **flat)
    R["i"], R["ii"] = META_I, META_II
    R["elapsed_s"] = round(time.time() - t0)
    (out / f"{a.draw}_meta.json").write_text(json.dumps(R, default=str))


def tail_from(cacheH, first_tok, n):
    """greedy continuation: tail = [first_tok] + (n - 1) greedy tokens after feeding first_tok to a copy of the cache"""
    c2 = copy.deepcopy(cacheH)
    lg, _ = W.feed(m, torch.tensor([[first_tok]], device=dev), c2)
    h_tok = int(lg.argmax(-1))
    dec = W.decode(m, c2, lg, n - 1)
    return torch.cat([torch.tensor([first_tok], device=dev), dec[0]]), h_tok, c2


gen = torch.Generator(device=dev).manual_seed(SEED + 40)
uid = 0
if "lang" in a.setups.split(","):
    from hybridmem.text.reply_openings_fr_de import PREFIX, PILOT_QUERIES
    from hybridmem.text.reply_openings_pilot import PILOT_PREFIX
    from hybridmem.text import reply_openings_en_es as ZD
    CTX = {"d1": ["c00", "c08"], "d2": ["c01", "c09"], "pilot": ["c02", "c10"]}[a.draw][:a.nctx]
    WORD = {"d1": "primary", "d2": "alt", "pilot": "primary"}[a.draw]
    HALF = {"d1": "A", "d2": "B"}
    INS = json.load(open(SH / "instructions.json"))["instructions"]["language"]
    QS_ALL = json.load(open(SH / "queries.json"))["queries"]
    CS_ALL = {c["id"]: c for c in json.load(open(SH / "contexts.json"))["contexts"]}
    if a.draw == "pilot":
        queries = [dict(id=f"p{i}", text=t) for i, t in enumerate(PILOT_QUERIES)][:a.nq]
    else:
        queries = [dict(id=q["id"], text=q["text"]) for q in QS_ALL if q["half"] == HALF[a.draw]][:a.nq]

    def opening(qid, lang):
        if qid.startswith("p"):
            i = int(qid[1:])
            return {"fr": PILOT_PREFIX[i][0], "de": PILOT_PREFIX[i][1], "en": ZD.PILOT_EN[i]}[lang]
        return {"fr": PREFIX[qid][0], "de": PREFIX[qid][1], "en": ZD.EN[qid]}[lang]

    def ids_of(text):
        return tok(text, add_special_tokens=False).input_ids

    STORE_I["lang"], STORE_II["lang"] = [], []
    META_I["lang"], META_II["lang"] = [], []
    ii_count = 0
    for dr in a.dirs.split(","):
        inst, hostl = ("fr", "de") if dr == "fr2de" else ("de", "fr")
        for qi, q in enumerate(queries):
            for ci, cid in [(0, CTX[qi % len(CTX)])]:                       # one context per query, alternating over the draw's contexts
                text = Z.USER_OPEN + INS[inst][WORD] + "\n\n" + CS_ALL[cid]["text"].strip() + "\n\n" + q["text"] + Z.SUFFIX_CLOSE
                pids = ids_of(text)
                fG = ids_of(opening(q["id"], hostl))[:K]
                fD = ids_of(opening(q["id"], inst))[:K]
                assert len(fG) == K and len(fD) == K, (q["id"], len(fG), len(fD))
                tS = time.time()
                _, base = W.feed(m, torch.tensor([pids], device=dev))
                cH = copy.deepcopy(base)
                W.feed(m, torch.tensor([fG[:K - 1]], device=dev), cH)
                Sh = [S_of(cH, l).clone() for l in LS]
                cD = copy.deepcopy(base)
                W.feed(m, torch.tensor([fD[:K - 1]], device=dev), cD)
                Sd = [S_of(cD, l).clone() for l in LS]
                lgd, _ = W.feed(m, torch.tensor([[fD[K - 1]]], device=dev), cD)
                d_tok = int(lgd.argmax(-1))
                tail, h_tok, _ = tail_from(cH, fG[K - 1], NT)
                meta = dict(setup="lang", dir=dr, q=q["id"], ctx=cid, d_tok=d_tok, h_tok=h_tok, valid=d_tok != h_tok, d=tok.decode([d_tok]), h=tok.decode([h_tok]))
                if "i" in PARTS:
                    r = edit_study(cH, Sh, Sd, tail, d_tok, h_tok, gen)
                    STORE_I["lang"].append(r)
                    META_I["lang"].append(meta)
                if "ii" in PARTS and qi < a.nii // len(a.dirs.split(",")):
                    rec, op = del_study(torch.tensor(pids + fG[:K], device="cpu"), torch.tensor(pids + fD[:K], device="cpu"), d_tok, uid)
                    rec.update(setup="lang", dir=dr, q=q["id"], ctx=cid)
                    rec["store_idx"] = len(STORE_II["lang"]) if op is not None else None
                    META_II["lang"].append(rec)
                    if op is not None:
                        STORE_II["lang"].append(op)
                    ii_count += 1
                uid += 1
                print("lang", dr, q["id"], cid, "valid", meta["valid"], "sec", round(time.time() - tS, 1), "tot", round(time.time() - t0), flush=True)
                del base, cH, cD, Sh, Sd
                torch.cuda.empty_cache()
        save()

# ------------------------------------------------------------------------------------------------------------ rows: list
if "list" in a.setups.split(","):
    from hybridmem.text import list_prompts_order as D
    from hybridmem import hybrid_cache as L35
    T_SAMP = 0.8
    CONDS = ["items_un", "people_un", "items_num", "people_num"]
    DEC = {}

    def dec1(i):
        if i not in DEC:
            DEC[i] = tok.decode([i])
        return DEC[i]

    def prompt_ids(P):
        return tok(Z.USER_OPEN + P["user"] + Z.SUFFIX_CLOSE, add_special_tokens=False).input_ids

    def ids_t(x):
        return torch.tensor(x, device=dev)
    DIG = {int(dd): tok(dd, add_special_tokens=False).input_ids[0] for dd in "123456789"}
    SEP = tok(D.SEP_CANDS[a.sep_idx], add_special_tokens=False).input_ids
    REX = {}

    def rex(k):
        if k not in REX:
            REX[k] = D.match_re(k)
        return REX[k]

    def line_items(line, keys):
        s = line.lower()
        return [j for j, k in enumerate(keys) if rex(k).search(s)]

    def sample_rows(pids, seed, nrow, maxnew=190, nl=5):
        g = torch.Generator(device=dev).manual_seed(seed)
        logits, cache = W.feed(m, ids_t([pids] * nrow))
        toks = [[] for _ in range(nrow)]
        cnt = [0] * nrow
        for _ in range(maxnew):
            p = torch.softmax(logits / T_SAMP, -1)
            cur = torch.multinomial(p, 1, generator=g)[:, 0]
            for b in range(nrow):
                t = int(cur[b]); toks[b].append(t); cnt[b] += dec1(t).count("\n")
            if min(cnt) >= nl:
                break
            logits = m(input_ids=cur[:, None], past_key_values=cache, use_cache=True).logits[:, -1].float()
        return toks

    def parse(toks, numbered):
        ends = []
        for i, t in enumerate(toks):
            s = dec1(t)
            if t == EOS:
                break
            kk = s.count("\n")
            if kk:
                if kk != 1 or not s.endswith("\n"):
                    if len(ends) >= 5:
                        break
                    return None
                ends.append(i)
                if len(ends) == 5:
                    break
        if len(ends) < 5:
            return None
        text = "".join(dec1(t) for t in toks[:ends[-1] + 1])
        lines = text.split("\n")[:5]
        if any(not x.strip() for x in lines):
            return None
        if numbered:
            DOT = tok(".", add_special_tokens=False).input_ids[0]
            for kk in (1, 2, 3, 4):
                e = ends[kk - 1]
                if len(toks) < e + 3 or toks[e + 1] != DIG[kk + 1] or toks[e + 2] != DOT:
                    return None
        return dict(c=ends, lines=lines)

    def pre_ids(rt, c, kk, numbered, sep):
        base = rt[:c[kk - 1] + 1]
        DOT = tok(".", add_special_tokens=False).input_ids[0]
        if numbered:
            return base + [DIG[kk + 1], DOT] + sep[:-1], sep[-1]
        return base + sep[:-1], sep[-1]

    def prefill_c(pids, toks):
        _, c = W.feed(m, ids_t([pids + toks]))
        return c

    STORE_I["list"], STORE_II["list"] = [], []
    META_I["list"], META_II["list"] = [], []
    ii_count = 0
    for cond in CONDS:
        ci = D.COND_IDX[cond]; numbered = cond.endswith("num")
        prompts = D.build(cond, a.nlist, SEED + ci * 100)
        for pi, P in enumerate(prompts):
            pid = prompt_ids(P); P["pids"] = pid; ok = False; keys = P["keys"]; O = P["order_keys"]
            exp = [keys.index(O[j]) for j in range(5)]
            for att in range(3):
                tks = sample_rows(pid, SEED * 1000 + ci * 100 + pi * 3 + att, 1)
                Rr = parse(tks[0], numbered)
                if Rr:
                    li_ = [line_items(x, keys) for x in Rr["lines"]]
                    if all(len(x) == 1 for x in li_) and [x[0] for x in li_] == exp:
                        ok = True
                        P["R"] = (tks[0], Rr)
                        break
            P["clean"] = ok
        for pi, P in enumerate(prompts):
            if not P["clean"]:
                R.setdefault("list_unclean", []).append(dict(cond=cond, idx=pi))
                continue
            tS = time.time()
            pid = P["pids"]; rt, Rr = P["R"]; c = Rr["c"]
            pre_h, fed = pre_ids(rt, c, 5, numbered, SEP)
            cH = prefill_c(pid, pre_h)
            Sh = [S_of(cH, l).clone() for l in LS]
            pre_d, _ = pre_ids(rt, c, 3, numbered, SEP)
            cD = prefill_c(pid, pre_d)
            Sd = [S_of(cD, l).clone() for l in LS]
            lgd, _ = W.feed(m, ids_t([[fed]]), cD)
            d_tok = int(lgd.argmax(-1))
            tail, h_tok, _ = tail_from(cH, fed, NT)
            meta = dict(setup="list", cond=cond, idx=pi, clean=True, d_tok=d_tok, h_tok=h_tok, valid=d_tok != h_tok, d=tok.decode([d_tok]), h=tok.decode([h_tok]))
            if "i" in PARTS:
                r = edit_study(cH, Sh, Sd, tail, d_tok, h_tok, gen)
                STORE_I["list"].append(r)
                META_I["list"].append(meta)
            if "ii" in PARTS and ii_count < a.nii and pi < max(1, a.nii // len(CONDS)):
                rec, op = del_study(torch.tensor(pid + pre_h + [fed]), torch.tensor(pid + pre_d + [fed]), d_tok, uid)
                rec.update(setup="list", cond=cond, idx=pi)
                rec["store_idx"] = len(STORE_II["list"]) if op is not None else None
                META_II["list"].append(rec)
                if op is not None:
                    STORE_II["list"].append(op)
                ii_count += 1
            uid += 1
            print("list", cond, pi, "valid", meta["valid"], "sec", round(time.time() - tS, 1), "tot", round(time.time() - t0), flush=True)
            del cH, cD, Sh, Sd
            torch.cuda.empty_cache()
        save()
save()
print("done", round(time.time() - t0), flush=True)
