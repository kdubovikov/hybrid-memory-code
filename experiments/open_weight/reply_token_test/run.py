"""pub43 ZP5 (wave 43, review O7): reply-span carrier test.  Cluster only.  Registration: [record ZP5, not released].
Code base: experiments/open_weight/first_token_routing/run.py (loaders, chat layouts, state put / grab, random tensors, class readout) with these changes: the unit is (source, reply prefix of k tokens, cue); the swapped / masked span is the REPLY
(and, secondarily, the source); runs are single-row prefills whose cache is expanded to the row batch with cache.reorder_cache; no generation.
Unit layout (chat):  seg1 = OPEN + Pc + X + "\\n\\n" + u + CLOSE ;  tokens = seg1 + R[:k] + tail.  Cue types: tail = the cue tokens (read at the last one).  Language: tail = the k-th reply token (k = 0: the last token of seg1);
the swap / mask is applied BEFORE the tail is fed (so for language the hidden reply span is k-1 tokens and the k-th reply token is the first token that sees the swapped state).
Runs (single row each, prefilled to the swap point): H = (Xa, Ra[:k]) host; DR = (Xa, Rb[:k]) reply donor; DS = (Xb, Ra[:k]) source donor (v0 only); PT = the pair partner's H.  k = 0: no reply; DS is also the insertion host.
Batch A (cache = H expanded): host | subR (S + conv := DR's) | subRS (S only) | subRC (conv only) | kvR (reply columns masked for every later token) | bothR | same (S + conv := PT's) | rg0..rg3 (S := S_H + c * random tensor,
  per-head Frobenius norm of S_DR - S_H, c in {0.5, 1, 2, 4}) | [v0:] subS | subSS | subSC | kvS (source columns masked) | bothS | rs0..rs3 (random tensors of S_DS - S_H).  Batch B (insertion; cache = DR expanded, or DS at k = 0):
  hostB | subB (S + conv := H's) | kvB (reply span, or the source span at k = 0, masked) | bothB.
Per row: lm_a, lm_b (log class mass of the value-a / value-b strings at the read token) and dl = L2 norm of (logits - host-row logits) over the vocabulary (activity at the read position, used only to pick the read-matched random scale).
Modes: par (identity checks, unscored), pilot (unscored; every variant), d1 / d2 (scored draws)."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L
from experiments.open_weight.reply_token_test import prompts as D
from hybridmem import language_classes as CLS

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", required=True, choices=["par", "pilot", "d1", "d2"])
ap.add_argument("--types", default=",".join(D.TYPES))
ap.add_argument("--variants", default=None, help="json {type: v} (scored jobs); pilot runs every variant")
ap.add_argument("--ks", default=None, help="comma list of k to run (default: all of the type's)")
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
CL = CLS.build(tok)
IDX = CLS.to_tensors(CL, dev)
LCOL = {"fr": 0, "de": 1, "en": 2}
Z = L.Z
if FAM == "qwen":
    OPEN, CLOSE = Z.USER_OPEN, Z.SUFFIX_CLOSE
else:
    _s = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=True)
    OPEN, CLOSE = _s.split("@@@")
print("loaded", a.model, FAM, "linear", len(LIN), torch.cuda.get_device_name(0), "sec", round(time.time() - t0), flush=True)
SC_GRID = [0.5, 1.0, 2.0, 4.0]
KMAX = 16
LAB = None
out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
R = {"mode": a.mode, "model": a.model, "cls_diag": CL["diag"], "cells": {}, "chk": {}, "gate_failures": []}
if out_path.exists() and a.mode in ("d1", "d2", "pilot"):
    R = json.load(open(out_path))                                          # resume: cells already in the file are skipped


def save():
    out_path.write_text(json.dumps(R, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------------ token plumbing
def ids_plain(s):
    return tok(s, add_special_tokens=False).input_ids


def fp_ids(strs):
    return sorted({int(ids_plain(s)[0]) for s in strs})


def seg1(s, rend):
    pre = OPEN + s["Pc"]
    X = s["Xa"] if rend == "a" else s["Xb"]
    full = pre + X + "\n\n" + s["u"] + CLOSE
    enc = tok(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    n0 = sum(1 for (st, e) in off if st < len(pre))
    nxe = sum(1 for (st, e) in off if st < len(pre) + len(X))
    assert 0 < n0 < nxe < len(ids), (n0, nxe, len(ids))
    return ids, n0, nxe


def prep_source(s):
    ia, n0, nxa = seg1(s, "a")
    ib, n0b, nxb = seg1(s, "b")
    assert n0 == n0b and ia[:n0] == ib[:n0], "prefix tokenisation differs between the two renditions"
    ra, rb = ids_plain(s["Ra"])[:KMAX], ids_plain(s["Rb"])[:KMAX]
    assert len(ra) == KMAX and len(rb) == KMAX, ("reply shorter than 16 tokens", s["id"], len(ra), len(rb))
    cues = [ids_plain(q["cue"]) if q.get("cue") else None for q in s["queries"]]
    return dict(ia=ia, ib=ib, n0=n0, nxa=nxa, nxb=nxb, ra=ra, rb=rb, cues=cues, tail=s["tail"])


def split_pre(ids1, r, k, tail, cue_ids):
    """-> (pre ids, tail ids, reply span (a, b) inside pre or None).  pre is prefilled, the swap / mask applies to it, the tail is fed afterwards."""
    if tail == "cue":
        pre = ids1 + r[:k]
        return pre, list(cue_ids), ((len(ids1), len(ids1) + k) if k > 0 else None)
    if k > 0:
        pre = ids1 + r[:k - 1]
        return pre, [r[k - 1]], ((len(ids1), len(ids1) + k - 1) if k > 1 else None)
    return ids1[:-1], [ids1[-1]], None


@torch.no_grad()
def prefill(ids, b=1):
    x = torch.tensor([ids] * b, device=dev)
    return m(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values


def expand(cache, n):
    cache.reorder_cache(torch.zeros(n, dtype=torch.long, device=dev))
    return cache


@torch.no_grad()
def feed(cache, x, mk):
    o = m(input_ids=x, past_key_values=cache, use_cache=True, attention_mask=mk, logits_to_keep=1)
    return o.logits[:, -1].float(), o.past_key_values


class Run:
    """cache + mask of a batch of rows sharing one host; hides = {row: [(a, b), ...]} spans masked for every later token."""

    def __init__(self, cache, n, nrow, hides):
        self.cache = cache
        self.mk = torch.ones(nrow, n, device=dev, dtype=torch.long)
        for r, spans in hides.items():
            for (x, y) in spans:
                self.mk[r, x:y] = 0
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


def put(cache, row, st, which="SC", S_add=None):
    for k, l in enumerate(LIN):
        if S_add is not None:
            L.S_of(cache, l)[row].copy_(S_add[k])
            continue
        if "S" in which:
            L.S_of(cache, l)[row].copy_(st["S"][k])
        if "C" in which:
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


def state_dist(Sa, Sb):
    return float(sum(((Sb["S"][k] - Sa["S"][k]) ** 2).sum() for k in range(len(LIN))).sqrt())


# ------------------------------------------------------------------------------------------------------------------ readout
def class_sets(q):
    if "_ids" not in q:
        q["_ids"] = (torch.tensor(fp_ids(q["a"]), device=dev), torch.tensor(fp_ids(q["b"]), device=dev))
        assert not (set(q["_ids"][0].tolist()) & set(q["_ids"][1].tolist())), ("class sets overlap", q["a"][:3], q["b"][:3])
    return q["_ids"]


def readout(lg, q):
    if q.get("cls_a"):
        cm = CLS.class_logmass(lg, IDX)[:, :3]
        return cm[:, LCOL[q["cls_a"]]], cm[:, LCOL[q["cls_b"]]]
    ia, ib = class_sets(q)
    lz = torch.logsumexp(lg, -1)
    return torch.logsumexp(lg[:, ia], -1) - lz, torch.logsumexp(lg[:, ib], -1) - lz


def record(lg, q, names):
    la, lb = readout(lg, q)
    dl = (lg - lg[0:1]).norm(dim=-1)
    return {nm: [round(float(la[i]), 4), round(float(lb[i]), 4), round(float(dl[i]), 3)] for i, nm in enumerate(names)}


# ------------------------------------------------------------------------------------------------------------------ one (source, k)
def row_names(k, hasS):
    nm = ["host"]
    if k > 0:
        nm += ["subR", "subRS", "subRC", "kvR", "bothR", "same"] + [f"rg{i}" for i in range(4)]
    else:
        nm += ["same"]
    if hasS:
        nm += ["subS", "subSS", "subSC", "kvS", "bothS"] + [f"rs{i}" for i in range(4)]
    return nm


@torch.no_grad()
def run_source(typ, v, srcs, P, si, k, split):
    s, p = srcs[si], P[si]
    pt = P[si ^ 1]
    ptsrc = srcs[si ^ 1]
    hasS = s["has_src"]
    tail = p["tail"]
    cue0 = p["cues"][0]
    preH, tailH, rsH = split_pre(p["ia"], p["ra"], k, tail, cue0)
    n_pre = len(preH)
    srcA = (p["n0"], p["nxa"])
    g = torch.Generator(device=dev)
    g.manual_seed(D.SEED0 * 7 + D.TYPES.index(typ) * 100000 + v * 10000 + si * 10 + k)
    # donors (single rows) ---------------------------------------------------------------------------------------------------------------
    Hc = prefill(preH, 1)
    stH = grab(Hc)
    if k > 0:
        preDR, tailDR, _ = split_pre(p["ia"], p["rb"], k, tail, cue0)
        DRc = prefill(preDR, 1)
        stDR = grab(DRc)
        RndR = frob_rand(stH, stDR, g)
    if hasS:
        preDS, _, _ = split_pre(p["ib"], p["ra"], k, tail, cue0)
        DSc = prefill(preDS, 1)
        stDS = grab(DSc)
        RndS = frob_rand(stH, stDS, g)
    prePT, _, _ = split_pre(pt["ia"], pt["ra"], k, tail, pt["cues"][0])
    PTc = prefill(prePT, 1)
    stPT = grab(PTc)
    del PTc
    # batch A ------------------------------------------------------------------------------------------------------------------------------
    names = row_names(k, hasS)
    nA = len(names)
    ix = {nm: i for i, nm in enumerate(names)}
    cacheA = expand(Hc, nA)
    hides = {}
    if k > 0 and rsH is not None:
        for nm in ("kvR", "bothR"):
            hides.setdefault(ix[nm], []).append(rsH)
    if hasS:
        for nm in ("kvS", "bothS"):
            hides.setdefault(ix[nm], []).append(srcA)
    for nm in names:
        if nm in ("subR", "bothR"):
            put(cacheA, ix[nm], stDR, "SC")
        elif nm == "subRS":
            put(cacheA, ix[nm], stDR, "S")
        elif nm == "subRC":
            put(cacheA, ix[nm], stDR, "C")
        elif nm == "same":
            put(cacheA, ix[nm], stPT, "SC")
        elif nm.startswith("rg"):
            c = SC_GRID[int(nm[2:])]
            put(cacheA, ix[nm], None, S_add=[stH["S"][i] + c * RndR[i] for i in range(len(LIN))])
        elif nm in ("subS", "bothS"):
            put(cacheA, ix[nm], stDS, "SC")
        elif nm == "subSS":
            put(cacheA, ix[nm], stDS, "S")
        elif nm == "subSC":
            put(cacheA, ix[nm], stDS, "C")
        elif nm.startswith("rs"):
            c = SC_GRID[int(nm[2:])]
            put(cacheA, ix[nm], None, S_add=[stH["S"][i] + c * RndS[i] for i in range(len(LIN))])
    RA = Run(cacheA, n_pre, nA, hides)
    # batch B (insertion) -----------------------------------------------------------------------------------------------------------------
    namesB = ["hostB", "subB", "kvB", "bothB"]
    if k > 0:
        cacheB, nB_pre, hB, tailB = DRc, len(preDR), rsH, None
    else:
        cacheB, nB_pre, hB, tailB = DSc, len(preDS), (p["n0"], p["nxb"]), None
    cacheB = expand(cacheB, 4)
    hidesB = {}
    if hB is not None:
        for r in (2, 3):
            hidesB.setdefault(r, []).append(hB)
    put(cacheB, 1, stH, "SC")
    put(cacheB, 3, stH, "SC")
    RB = Run(cacheB, nB_pre, 4, hidesB)
    units = []
    ex = dict(dn_R=round(state_dist(stH, stDR), 4) if k > 0 else None, dn_S=round(state_dist(stH, stDS), 4) if hasS else None)
    for j, q in enumerate(s["queries"]):
        tA = p["cues"][j] if tail == "cue" else tailH
        if tail == "cue":
            tB = tA
        else:
            tB = [p["rb"][k - 1]] if k > 0 else tailH
        rA, rB = RA.clone(), RB.clone()
        lgA, lgB = rA.feed(tA), rB.feed(tB)
        u = dict(s=si, j=j, k=k, A=record(lgA, q, names), B=record(lgB, q, namesB), **ex)
        units.append(u)
    return units


# ------------------------------------------------------------------------------------------------------------------ identity checks (par)
@torch.no_grad()
def identity_checks():
    out = {}
    for typ, k in (("sent", 4), ("lang", 4), ("copyR", 16), ("sent", 0), ("lang", 0)):
        v = 0 if typ != "copyR" else 0
        srcs = D.sources(typ, "pilot", v, ns=4, nq=2)
        P = [prep_source(s) for s in srcs]
        s, p = srcs[0], P[0]
        q = s["queries"][0]
        tag = f"{typ}_k{k}"
        pre, tl, rs = split_pre(p["ia"], p["ra"], k, p["tail"], p["cues"][0])
        # (1) tail identity: one full forward of pre + tail  ==  prefill(pre) then feed(tail)
        full = m(input_ids=torch.tensor([pre + tl], device=dev), use_cache=True, logits_to_keep=1).logits[:, -1].float()
        c1 = prefill(pre, 1)
        lg_split = Run(c1, len(pre), 1, {}).feed(tl)
        out[f"tail_split_vs_full_{tag}"] = float((full - lg_split).abs().max())
        # (2) expanded cache row == batch prefill row == single row
        cb = prefill(pre, 3)
        lg_batch = Run(cb, len(pre), 3, {}).feed(tl)
        ce = expand(prefill(pre, 1), 3)
        lg_exp = Run(ce, len(pre), 3, {}).feed(tl)
        out[f"expand_vs_batchprefill_{tag}"] = float((lg_exp - lg_batch).abs().max())
        out[f"batch_vs_single_{tag}"] = float((lg_exp[0:1] - lg_split).abs().max())
        # (3) all-ones mask == no mask path
        c2 = prefill(pre, 3)
        x = torch.as_tensor(tl, device=dev)[None].expand(3, -1).contiguous()
        lg_nomask = m(input_ids=x, past_key_values=c2, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        out[f"allones_mask_vs_nomask_{tag}"] = float((lg_exp - lg_nomask).abs().max())
        # (4) own-state put is a no-op
        c3 = expand(prefill(pre, 1), 3)
        st = grab(c3)
        put(c3, 1, st, "SC")
        lg_self = Run(c3, len(pre), 3, {}).feed(tl)
        out[f"ownstate_vs_untouched_{tag}"] = float((lg_self[1] - lg_exp[1]).abs().max())
        # (5) masks and substitutions change the logits; hidden rows agree
        donor_r = p["rb"] if k > 0 else p["ra"]
        dpre, _, _ = split_pre(p["ib"] if k == 0 else p["ia"], donor_r, k, p["tail"], p["cues"][0])
        stD = grab(prefill(dpre, 1))
        c4 = expand(prefill(pre, 1), 4)
        put(c4, 1, stD, "SC")
        hide = rs if (k > 0 and rs is not None) else (p["n0"], p["nxa"])
        r4 = Run(c4, len(pre), 4, {2: [hide], 3: [hide]})
        lg4 = r4.feed(tl)
        out[f"mask_changes_logits_{tag}"] = float((lg4[2] - lg4[0]).abs().max())
        out[f"sub_changes_logits_{tag}"] = float((lg4[1] - lg4[0]).abs().max())
        out[f"hidden_rows_agree_{tag}"] = float((lg4[2] - lg4[3]).abs().max())
        # (6) random tensors: per-head Frobenius norms equal the substitution's
        g = torch.Generator(device=dev)
        g.manual_seed(1)
        stH = grab(prefill(pre, 1))
        Rnd = frob_rand(stH, stD, g)
        err = 0.0
        for i in range(len(LIN)):
            nd = (stD["S"][i] - stH["S"][i]).flatten(1).norm(dim=1)
            err = max(err, float((Rnd[i].flatten(1).norm(dim=1) - nd).abs().max() / nd.max().clamp_min(1e-12)))
        out[f"rand_norm_relerr_{tag}"] = err
        la, lb = readout(lg_exp[0:1], q)
        out[f"mass_max_{tag}"] = float((la.exp() + lb.exp()).max())
        out[f"hide_tokens_{tag}"] = int(hide[1] - hide[0])
    ok = (all(v < 2e-2 for k_, v in out.items() if k_.startswith(("tail_split", "expand_vs", "batch_vs", "allones", "ownstate", "hidden_rows", "rand_norm"))) and
          all(v > 1e-3 for k_, v in out.items() if k_.startswith(("mask_changes", "sub_changes"))) and all(v <= 1.0001 for k_, v in out.items() if k_.startswith("mass_max")))
    out["all_identity_pass"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------------------------ main
types = a.types.split(",")
variants = json.load(open(a.variants)) if a.variants else {}
if a.mode == "par":
    R["chk"] = identity_checks()
    print(json.dumps(R["chk"]), flush=True)
    R["elapsed_s"] = round(time.time() - t0)
    save()
    sys.exit(0 if R["chk"]["all_identity_pass"] else 3)

split = "pilot" if a.mode == "pilot" else a.mode
plan = []
for typ in types:
    vs = range(D.NV[typ]) if a.mode == "pilot" else [int(variants.get(typ, 0))]
    for v in vs:
        kk = D.ks_for(typ, v)
        if a.ks:
            kk = [k for k in kk if k in [int(x) for x in a.ks.split(",")]]
        for k in kk:
            plan.append((typ, v, k))
for (typ, v, k) in plan:
    key = f"{typ}.v{v}.k{k}"
    if key in R["cells"]:
        continue
    srcs = D.sources(typ, split, v, ns=a.nsrc, nq=a.nq)
    P = [prep_source(s) for s in srcs]
    units = []
    for si in range(len(srcs)):
        units += run_source(typ, v, srcs, P, si, k, split)
    R["cells"][key] = dict(typ=typ, v=v, k=k, split=split, n_src=len(srcs), n_q=len(srcs[0]["queries"]), units=units, src_ids=[x["id"] for x in srcs],
                           n_tok_seg1=[len(x["ia"]) for x in P])
    print(key, "units", len(units), "sec", round(time.time() - t0), "peakGB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    save()
R["elapsed_s"] = round(time.time() - t0)
R["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
save()
print("done", R["elapsed_s"], flush=True)
