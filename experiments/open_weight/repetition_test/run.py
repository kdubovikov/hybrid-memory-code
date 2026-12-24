"""pub43 ZP3 (wave 43): GRADED MIDDLE -- state substitution vs attention masking for a copied fact whose frequency, competitors and wording are varied (8 cells, 32-line passages).  Cluster only.
Registration: [record ZP3, not released].  Code adapted from pub42_zo3_main.py (ZO3): same rows, same operations, same readout machinery; differences: data module experiments.open_weight.repetition_test.prompts (cells),
raw layout only, first-token readout only (no generation), a twin-state row (same cities / wordings / slots, other entity names), competitor-city log masses recorded at the readout position,
a key-capture mode (mode kc) that measures the cosine between the L2-normalised keys written at the city tokens of repeated statements.
Layout of every unit: [prefix P][source span X (value a or b)]["\\n"][filler of D = 32 digit tokens][query].  X is the hidden range [n0, nxe) (tokens that start inside X).
Per source the filler is run once and the queries are fed from the cached post-filler state:
  batch A (host = Xa, target city A): rows host | sub (S, conv := those of host Xb) | kv (attention to X masked for every later token, state intact) | both (sub + kv) |
      same (S, conv := those of the NEXT-but-one source's Xa: other entities and cities) | twin (S, conv := those of the TWIN's Xa: same cities and wordings, other entity names) |
      rand (S := S_host + random tensor with the per-head Frobenius norm of (S_b - S_a));
  batch A1 (host = Xa) row randm (the same tensor times c = clip(||S_sub - S_host|| / ||S_rand - S_host|| at the end of the filler, 0.25, 16): the read-matched control);
  batch B (host = Xb): rows host | sub (S, conv := those of Xa) | kv | both (insertion closures).
Readout at the first token after the query: lm_a, lm_b = log next-token mass of the first piece of ' A' and ' B' (the two renditions' target cities); lc = the same for each of the 3 competitor cities.
M = lm_a - lm_b.   Modes: par (identity and capture checks, unscored), kc (key-cosine measurement, unscored), pilot (screen: host rows + a small full run), d1 / d2 (scored draws)."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L
from experiments.open_weight.repetition_test import prompts as D

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", required=True, choices=["par", "kc", "pilot", "d1", "d2"])
ap.add_argument("--cells", default=",".join(D.CELLS))
ap.add_argument("--nsrc", type=int, default=None)
ap.add_argument("--nq", type=int, default=None)
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
FAM = L.family(a.model)
L.install(FAM, "fla")
m, tok = L.load(a.model)
LIN = L.lin_layers(m)
dev = "cuda"
print("loaded", a.model, FAM, "linear", len(LIN), torch.cuda.get_device_name(0), "sec", round(time.time() - t0), flush=True)
ROWS_A = ["host", "sub", "kv", "both", "same", "twin", "rand", "randm"]
ROWS_B = ["host", "sub", "kv", "both"]
out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
R = {"mode": a.mode, "model": a.model, "rows_A": ROWS_A, "rows_B": ROWS_B, "types": {}, "chk": {}, "gate_failures": [], "kc": {}}
if out_path.exists() and a.mode in ("d1", "d2", "pilot", "kc"):
    R = json.load(open(out_path))                                              # resume: cells already in the file are skipped


def save():
    out_path.write_text(json.dumps(R, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------------ key capture (kc mode and the par no-op check)
CAP = {"on": False, "cur": None, "data": {}}


def _rec(q, k):
    l = CAP["cur"]
    k = k[0].detach().float()
    k = k * torch.rsqrt((k * k).sum(-1, keepdim=True) + 1e-6)                  # the delta rule L2-normalises q and k in the kernel
    CAP["data"][l] = k.contiguous()


def _wrap(mod, names):
    for nm in names:
        orig = getattr(mod, nm)
        if getattr(orig, "_zp3", False):
            continue

        def f(*aa, _o=orig, **kw):
            if CAP["on"]:
                _rec(aa[0], aa[1])
            return _o(*aa, **kw)
        f._zp3 = True
        setattr(mod, nm, f)


_mod = L.OM if FAM == "olmo" else L.Z.QM
_wrap(_mod, ["torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule"])
for _n, _mm in m.named_modules():
    if hasattr(_mm, "layer_idx") and hasattr(_mm, "A_log") and hasattr(_mm, "dt_bias"):
        def _pre(mod_, args, l=_mm.layer_idx):
            CAP["cur"] = l
        _mm.register_forward_pre_hook(_pre)


# ------------------------------------------------------------------------------------------------------------------ token plumbing
def fp_ids(strs):
    return sorted({int(tok(s, add_special_tokens=False).input_ids[0]) for s in strs})


def encode(P, X):
    full = P + X + "\n"
    enc = tok(full, add_special_tokens=True, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    n0 = sum(1 for (s, e) in off if s < len(P))
    nxe = sum(1 for (s, e) in off if s < len(P) + len(X))
    assert 0 < n0 < nxe <= len(ids), (n0, nxe, len(ids))
    return ids, n0, nxe, off


def ids_plain(s):
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def prefill(ids, b):
    x = torch.tensor([ids] * b, device=dev)
    return m(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values


@torch.no_grad()
def feed(cache, x, mk):
    o = m(input_ids=x, past_key_values=cache, use_cache=True, attention_mask=mk, logits_to_keep=1)
    return o.logits[:, -1].float(), o.past_key_values


class Run:
    """cache + mask of a batch of rows sharing one host."""

    def __init__(self, cache, n, nrow, hide_rows, span):
        self.cache = cache
        self.mk = torch.ones(nrow, n, device=dev, dtype=torch.long)
        for i in hide_rows:
            self.mk[i, span[0]:span[1]] = 0
        self.nrow = nrow

    def feed(self, ids_1d):
        x = torch.as_tensor(ids_1d, device=dev)[None].expand(self.nrow, -1).contiguous()
        self.mk = torch.cat([self.mk, torch.ones(self.nrow, x.shape[1], device=dev, dtype=torch.long)], 1)
        lg, self.cache = feed(self.cache, x, self.mk)
        return lg

    def clone(self):
        c = Run.__new__(Run)
        c.cache, c.mk, c.nrow = copy.deepcopy(self.cache), self.mk.clone(), self.nrow
        return c


def grab(cache):
    return dict(S=[L.S_of(cache, l)[0].clone() for l in LIN], C=[L.C_of(cache, l)[0].clone() for l in LIN])


def put(cache, row, st, S_add=None):
    for k, l in enumerate(LIN):
        L.S_of(cache, l)[row].copy_(st["S"][k] if S_add is None else S_add[k])
        if S_add is None:
            L.C_of(cache, l)[row].copy_(st["C"][k])


def frob_rand(Sa, Sb, g):
    outs = []
    for k in range(len(LIN)):
        d = Sb["S"][k] - Sa["S"][k]
        r = torch.randn(d.shape, generator=g, device=dev)
        nd = d.flatten(1).norm(dim=1)
        nr = r.flatten(1).norm(dim=1).clamp_min(1e-12)
        outs.append(r * (nd / nr).view(-1, 1, 1))
    return outs


def dn_rows(cache, rows, ref=0):
    tot = torch.zeros(len(rows), device=dev)
    for l in LIN:
        S = L.S_of(cache, l).float()
        for k, r in enumerate(rows):
            tot[k] += ((S[r] - S[ref]) ** 2).sum()
    return tot.sqrt().tolist()


# ------------------------------------------------------------------------------------------------------------------ readout
def class_sets(q):
    if "_ids" not in q:
        ia_, ib_ = set(fp_ids(q["a"])), set(fp_ids(q["b"]))
        ics = [set(fp_ids(c)) for c in q["c"]]
        allc = ia_ | ib_
        for s_ in ics:
            allc |= s_
        assert len(ia_) == 1 and len(ib_) == 1 and all(len(s_) == 1 for s_ in ics) and len(allc) == 2 + len(ics), ("first pieces of the five cities are not unique", q["a"], q["b"], q["c"])
        q["_ids"] = (torch.tensor(sorted(ia_), device=dev), torch.tensor(sorted(ib_), device=dev), [torch.tensor(sorted(s_), device=dev) for s_ in ics])
    return q["_ids"]


def readout(lg, q):
    """-> (lm_a, lm_b, [lm_c0, lm_c1, lm_c2]) per row, [R]."""
    ia, ib, ics = class_sets(q)
    lz = torch.logsumexp(lg, -1)
    return torch.logsumexp(lg[:, ia], -1) - lz, torch.logsumexp(lg[:, ib], -1) - lz, [torch.logsumexp(lg[:, ic], -1) - lz for ic in ics]


def record(run, lg, q, rows):
    la, lb, lcs = readout(lg, q)
    out = {}
    for i, nm in enumerate(rows):
        out[nm] = [round(float(la[i]), 4), round(float(lb[i]), 4), int(lg[i].argmax()), 0, [round(float(lc[i]), 4) for lc in lcs]]
    return out


# ------------------------------------------------------------------------------------------------------------------ one source
def prep_sources(srcs):
    """phase 1: tokenise, prefill the single-row hosts and the twin, keep their (S, conv)."""
    P = []
    for s in srcs:
        ia, n0, nxa, _ = encode(s["P"], s["Xa"])
        ib, n0b, nxb, _ = encode(s["P"], s["Xb"])
        it, n0t, nxt, _ = encode(s["P"], s["Xt"])
        assert n0 == n0b == n0t and ia[:n0] == ib[:n0] == it[:n0], "prefix tokenisation differs between the renditions"
        ca, cb, ct = prefill(ia, 1), prefill(ib, 1), prefill(it, 1)
        P.append(dict(ia=ia, ib=ib, n0=n0, nxa=nxa, nxb=nxb, Sa=grab(ca), Sb=grab(cb), Sw=grab(ct)))
        del ca, cb, ct
    return P


def filler_ids(si, split):
    rng = np.random.default_rng([D.SEED0, 90, si, D.FILLER_D, 0 if split == "pilot" else 1])
    ids = ids_plain(D.filler_text(rng, D.FILLER_D))
    assert len(ids) >= D.FILLER_D, len(ids)
    return ids[:D.FILLER_D]


@torch.no_grad()
def run_source(cell, srcs, P, si, split, hostonly):
    s, p = srcs[si], P[si]
    nb = P[(si + 2) % len(srcs)]
    qs = s["queries"]
    g = torch.Generator(device=dev)
    g.manual_seed(D.SEED0 * 7 + list(D.CELLS).index(cell) * 100000 + si)
    Rnd = frob_rand(p["Sa"], p["Sb"], g)
    spanA, spanB = (p["n0"], p["nxa"]), (p["n0"], p["nxb"])
    fid = filler_ids(si, split)
    if hostonly:
        RA = Run(prefill(p["ia"], 1), len(p["ia"]), 1, [], spanA)
        RB = Run(prefill(p["ib"], 1), len(p["ib"]), 1, [], spanB)
        RA.feed(fid); RB.feed(fid)
        runs = [("A", RA, ["host"]), ("B", RB, ["host"])]
        extra = {}
    else:
        nA = 7
        ca = prefill(p["ia"], nA)
        put(ca, 1, p["Sb"]); put(ca, 3, p["Sb"]); put(ca, 4, nb["Sa"]); put(ca, 5, p["Sw"])
        put(ca, 6, p["Sa"], S_add=[p["Sa"]["S"][k] + Rnd[k] for k in range(len(LIN))])
        RA = Run(ca, len(p["ia"]), nA, [2, 3], spanA)
        cb4 = prefill(p["ib"], 4)
        put(cb4, 1, p["Sa"]); put(cb4, 3, p["Sa"])
        RB = Run(cb4, len(p["ib"]), 4, [2, 3], spanB)
        RA.feed(fid); RB.feed(fid)
        dn = dn_rows(RA.cache, [1, 6], 0)
        coef = float(np.clip(dn[0] / max(dn[1], 1e-9), 0.25, 16.0))
        c1 = prefill(p["ia"], 1)
        put(c1, 0, p["Sa"], S_add=[p["Sa"]["S"][k] + coef * Rnd[k] for k in range(len(LIN))])
        RM = Run(c1, len(p["ia"]), 1, [], spanA)
        RM.feed(fid)
        runs = [("A", RA, ROWS_A[:7]), ("B", RB, ROWS_B), ("M", RM, ["randm"])]
        extra = dict(dn_sub=round(dn[0], 4), dn_rand=round(dn[1], 4), coef=round(coef, 4))
    units = []
    for j, q in enumerate(qs):
        u = dict(s=si, j=j, D=D.FILLER_D, **extra)
        qi = ids_plain(q["q"])
        for tag, r0, rn in runs:
            r = r0.clone()
            lg = r.feed(qi)
            u[tag] = record(r, lg, q, rn)
        units.append(u)
    return units


def enc_stats(P):
    return dict(n_tok_a=[len(p["ia"]) for p in P], span=[p["nxa"] - p["n0"] for p in P])


# ------------------------------------------------------------------------------------------------------------------ key cosine (kc mode)
def tok_index(off, char):
    for t, (s_, e_) in enumerate(off):
        if e_ > char:
            return t
    raise ValueError(char)


def cos_stats(Kl, pos_sets):
    """Kl [T, H, d] (unit-norm rows).  pos_sets: dict name -> list of token indices.  -> dict of per-layer scalars (mean over heads and pairs)."""
    def within(ix):
        X = Kl[ix]
        G = torch.einsum("ihd,jhd->hij", X, X)
        n = len(ix)
        off = ~torch.eye(n, dtype=torch.bool, device=dev)
        return float(G[:, off].mean())

    def between(ix, jx):
        G = torch.einsum("ihd,jhd->hij", Kl[ix], Kl[jx])
        return float(G.mean())
    out = {}
    T = pos_sets["T"]
    if len(T) >= 2:
        out["TT"] = within(T)
    for j in range(D.MC):
        c = pos_sets.get(f"C{j}", [])
        if len(c) >= 2:
            out[f"C{j}C{j}"] = within(c)
        if c and T:
            out[f"TC{j}"] = between(T, c)
    if pos_sets.get("N") and T:
        out["TN"] = between(T, pos_sets["N"])
    return out


@torch.no_grad()
def kc_run(cell, srcs):
    res = []
    for s in srcs:
        ids, n0, nxa, off = encode(s["P"], s["Xa"])
        CAP.update(on=True, data={})
        prefill(ids, 1)
        CAP["on"] = False
        assert len(CAP["data"]) == len(LIN), (len(CAP["data"]), len(LIN))
        ps = {"T": [], "N": []}
        for j in range(D.MC):
            ps[f"C{j}"] = []
        for (z, e, kind, ch) in D.city_chars(s):
            t = tok_index(off, len(s["P"]) + ch)
            ps["T" if e == 0 else f"C{e - 1}"].append(t)
        for (z, ch) in D.neutral_char(s):
            ps["N"].append(tok_index(off, len(s["P"]) + ch))
        ps["N"] = ps["N"][:8]
        per_layer = {l: cos_stats(CAP["data"][l], ps) for l in LIN}
        res.append(dict(s=s["s"], npos={k: len(v) for k, v in ps.items()}, layers=per_layer))
        CAP["data"] = {}
    return res


# ------------------------------------------------------------------------------------------------------------------ identity checks (par mode)
@torch.no_grad()
def identity_checks():
    out = {}
    srcs = D.sources("pilot", "k8_eq_P", ns=3, nq=2)
    P = prep_sources(srcs)
    s, p = srcs[0], P[0]
    q = s["queries"][0]
    qi = ids_plain(q["q"])
    fid = filler_ids(0, "pilot")
    spanA = (p["n0"], p["nxa"])
    base = Run(prefill(p["ia"], 3), len(p["ia"]), 3, [], spanA)
    base.feed(fid)
    lg_ones = base.clone().feed(qi)
    c0 = prefill(p["ia"], 3)
    x = torch.as_tensor((fid + qi), device=dev)[None].expand(3, -1).contiguous()
    lg_nomask = m(input_ids=x, past_key_values=c0, use_cache=True, logits_to_keep=1).logits[:, -1].float()
    out["allones_mask_vs_nomask"] = float((lg_ones - lg_nomask).abs().max())
    c1 = prefill(p["ia"], 3)
    put(c1, 1, p["Sa"])
    r1 = Run(c1, len(p["ia"]), 3, [], spanA)
    r1.feed(fid)
    lg_self = r1.feed(qi)
    out["ownstate_vs_untouched"] = float((lg_self[1] - lg_ones[1]).abs().max())
    r_single = Run(prefill(p["ia"], 1), len(p["ia"]), 1, [], spanA)
    r_single.feed(fid)
    lg_single = r_single.feed(qi)
    out["batch_vs_single"] = float((lg_ones[0:1] - lg_single).abs().max())
    c2 = prefill(p["ia"], 3)
    put(c2, 1, p["Sb"])
    r2 = Run(c2, len(p["ia"]), 3, [2], spanA)
    r2.feed(fid)
    lg2 = r2.feed(qi)
    out["mask_changes_logits"] = float((lg2[2] - lg2[0]).abs().max())
    out["sub_changes_logits"] = float((lg2[1] - lg2[0]).abs().max())
    c2b = prefill(p["ia"], 3)
    put(c2b, 1, p["Sw"])
    r2b = Run(c2b, len(p["ia"]), 3, [], spanA)
    r2b.feed(fid)
    lg2b = r2b.feed(qi)
    out["twin_changes_logits"] = float((lg2b[1] - lg2b[0]).abs().max())
    g = torch.Generator(device=dev)
    g.manual_seed(1)
    Rnd = frob_rand(p["Sa"], p["Sb"], g)
    err = 0.0
    for k in range(len(LIN)):
        nd = (p["Sb"]["S"][k] - p["Sa"]["S"][k]).flatten(1).norm(dim=1)
        err = max(err, float((Rnd[k].flatten(1).norm(dim=1) - nd).abs().max() / nd.max().clamp_min(1e-12)))
    out["rand_norm_relerr"] = err
    la, lb, lcs = readout(lg_ones, q)
    out["mass_max"] = float((la.exp() + lb.exp() + sum(lc.exp() for lc in lcs)).max())
    out["hide_range_tokens"] = int(p["nxa"] - p["n0"])
    c3 = prefill(p["ia"], 2)
    r3 = Run(c3, len(p["ia"]), 2, [0, 1], spanA)
    r3.feed(fid)
    lg3 = r3.feed(qi)
    out["hidden_rows_agree"] = float((lg3[0] - lg3[1]).abs().max())
    # key capture: a no-op for the logits, unit-norm keys, one tensor per linear layer, full length
    CAP.update(on=True, data={})
    lgc = Run(prefill(p["ia"], 1), len(p["ia"]), 1, [], spanA)
    CAP["on"] = False
    lgc.feed(fid)
    lg_cap = lgc.feed(qi)
    out["capture_noop_logits"] = float((lg_cap - lg_single).abs().max())
    out["capture_layers_ok"] = bool(len(CAP["data"]) == len(LIN))
    out["capture_len_ok"] = bool(all(v.shape[0] == len(p["ia"]) for v in CAP["data"].values()))
    out["capture_unit_norm_err"] = float(max(float((v.norm(dim=-1) - 1).abs().max()) for v in CAP["data"].values()))
    CAP["data"] = {}
    ok = (all(v < 2e-2 for k, v in out.items() if k.startswith(("allones", "ownstate", "batch_vs", "rand_norm", "hidden_rows", "capture_noop"))) and
          all(v > 1e-3 for k, v in out.items() if k.endswith("changes_logits")) and out["mass_max"] <= 1.0001 and out["capture_layers_ok"] and out["capture_len_ok"] and
          out["capture_unit_norm_err"] < 1e-2)
    out["all_identity_pass"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------------------------ main
cells = a.cells.split(",")
if a.mode == "par":
    R["chk"] = identity_checks()
    print(json.dumps(R["chk"]), flush=True)
    R["elapsed_s"] = round(time.time() - t0)
    save()
    sys.exit(0 if R["chk"]["all_identity_pass"] else 3)

if a.mode == "kc":
    for cell in cells:
        if cell in R["kc"]:
            continue
        srcs = D.sources("pilot", cell, ns=a.nsrc or 8, nq=1)
        R["kc"][cell] = kc_run(cell, srcs)
        print("kc", cell, "sources", len(srcs), "sec", round(time.time() - t0), flush=True)
        save()
    R["elapsed_s"] = round(time.time() - t0)
    save()
    sys.exit(0)

split = "pilot" if a.mode == "pilot" else a.mode
plan = []
if a.mode == "pilot":
    plan += [(c, True, 8, 2) for c in cells]
    plan += [(c, False, 4, 2) for c in ("k1_eq", "k8_abs_P", "k8_eq_P") if c in cells]
else:
    plan += [(c, False, a.nsrc, a.nq) for c in cells]
for (cell, hostonly, ns, nq) in plan:
    key = cell + (".host" if hostonly else (".full" if a.mode == "pilot" else ""))
    if key in R["types"]:
        continue
    srcs = D.sources(split, cell, ns=ns, nq=nq)
    P = prep_sources(srcs)
    units = []
    for si in range(len(srcs)):
        units += run_source(cell, srcs, P, si, split, hostonly)
    R["types"][key] = dict(cell=cell, split=split, hostonly=hostonly, n_src=len(srcs), n_q=len(srcs[0]["queries"]), units=units, enc=enc_stats(P), src_ids=[x["id"] for x in srcs])
    print(key, "units", len(units), "sec", round(time.time() - t0), "peakGB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    save()
R["elapsed_s"] = round(time.time() - t0)
R["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
save()
print("done", R["elapsed_s"], flush=True)
