"""pub43 ZP2 (wave 43, review O4 + audit42 7.3 #1): scope of the state clause -- state substitution vs attention masking for script, case, count digit, keyed / aggregate language questions, topic, register.
Cluster only.  Registration: [record ZP2, not released].  Code base: experiments/open_weight/first_token_routing/run.py (ZO1: five production loaders incl. chat layouts, pair-partner placebo, the same rows and closures) with these changes:
data module experiments.open_weight.intermediate_properties.prompts (arms, variants); class-set overlaps are trimmed and logged (ZO3); tokenizer-derived script / case classes (byte-level: Cyrillic lead bytes 0xD0 / 0xD1 vs ASCII-letter pieces; all-caps pieces of
>= 2 letters vs pieces with a lower-case letter); the digit queries of `cnt` adapt to tokenizers where ' 5' is two tokens; the `same` placebo row takes the source's `partner` (same value role by construction); scored jobs
generate no tokens (gate = first-token margins, ZO3 rule), pilots generate 6; the norm-matched random row keeps ZO1's name `randn` (norm over all heads at the end of the filler, NOT read-matched).
Layout of every unit: base  [prefix P][source span X (value a or b)]["\\n"][filler of D digit tokens][query qb]
                      chat  [OPEN + Pc][X]["\\n"][filler]["\\n\\n" + u + CLOSE + stem]
X is the hidden range [n0, nxe) (tokens that start inside X).  Rows per source and D (filler run once, the queries fed from the cached post-filler state):
  batch A (host = Xa): host | sub (S, conv := those of host Xb) | kv (attention to X masked for every later token, state intact) | both | same (S, conv := partner's Xa) | rand (S := S_host + random tensor with the per-head
  Frobenius norm of S_b - S_a); batch A1: randn (that tensor x c, c = clip(||S_sub - S_host|| / ||S_rand - S_host||, 0.25, 16)); batch B (host = Xb): host | sub (state := that of Xa) | kv | both (insertion closures).
Readout at the first token after the query: lm_a, lm_b = log next-token mass of the value-a / value-b strings or classes; M = lm_a - lm_b.   Modes: par (identity checks, unscored), pilot (unscored), d1 / d2 (scored)."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L
from experiments.open_weight.intermediate_properties import prompts as D
from hybridmem import language_classes as CLS

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", required=True, choices=["par", "pilot", "d1", "d2"])
ap.add_argument("--arms", default=",".join(D.ARMS))
ap.add_argument("--dists", default="32")
ap.add_argument("--variants", default=None, help="json {arm: v} (scored jobs); the pilot runs every variant")
ap.add_argument("--full", default=None, help="pilot pass 2: comma list of arm:v run with all rows (default: every arm at v0, plus v1 of scr, rus, case)")
ap.add_argument("--gen", type=int, default=None, help="generated tokens per row (default 6 in the pilot, 0 in scored jobs)")
ap.add_argument("--chat", action="store_true", help="instruct model: chat layout (OPEN + Pc ... CLOSE + stem)")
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
if a.chat:
    if FAM == "qwen":
        OPEN, CLOSE = Z.USER_OPEN, Z.SUFFIX_CLOSE                       # non-thinking assistant opening, as ZL4 / Z3
    else:
        _s = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=True)
        OPEN, CLOSE = _s.split("@@@")                                    # includes the default system turn, as ZL4
else:
    OPEN = CLOSE = ""


def qtext(q):
    """text appended after the filler: base qb, or chat '\\n\\n' + user part + assistant opening + stem."""
    return ("\n\n" + q["u"] + CLOSE + q["stem"]) if a.chat else q["qb"]


print("loaded", a.model, FAM, "linear", len(LIN), torch.cuda.get_device_name(0), "sec", round(time.time() - t0), flush=True)
ROWS_A = ["host", "sub", "kv", "both", "same", "rand", "randn"]
ROWS_B = ["host", "sub", "kv", "both"]
LAB = {"none": 0, "a": 1, "b": 2}
out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
R = {"mode": a.mode, "model": a.model, "rows_A": ROWS_A, "rows_B": ROWS_B, "cls_diag": CL["diag"], "dists": a.dists, "overlap": [], "types": {}, "chk": {}, "gate_failures": []}
if out_path.exists() and a.mode in ("d1", "d2", "pilot"):
    R = json.load(open(out_path))                                              # resume: types already in the file are skipped


def save():
    out_path.write_text(json.dumps(R, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------------ token plumbing
def fp_ids(strs):
    ids = set()
    for s in strs:
        t = tok(s, add_special_tokens=False).input_ids
        ids.add(int(t[0]))
    return sorted(ids)


def encode(P, X):
    full = P + X + "\n"
    enc = tok(full, add_special_tokens=not a.chat, return_offsets_mapping=True)
    ids, off = enc["input_ids"], enc["offset_mapping"]
    n0 = sum(1 for (s, e) in off if s < len(P))
    nxe = sum(1 for (s, e) in off if s < len(P) + len(X))
    assert 0 < n0 < nxe <= len(ids), (n0, nxe, len(ids))
    return ids, n0, nxe


def ids_plain(s):
    return tok(s, add_special_tokens=False).input_ids


@torch.no_grad()
def prefill(ids, b):
    x = torch.tensor([ids] * b, device=dev)
    return m(input_ids=x, use_cache=True, logits_to_keep=1).past_key_values


@torch.no_grad()
def feed(cache, x, mk):
    """x [R, T] ids, mk [R, past + T] mask (always passed, so every row takes the same code path)."""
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

    def decode(self, lg, n):
        toks, cur = [], lg.argmax(-1)
        for _ in range(n):
            toks.append(cur)
            self.mk = torch.cat([self.mk, torch.ones(self.nrow, 1, device=dev, dtype=torch.long)], 1)
            lg, self.cache = feed(self.cache, cur[:, None], self.mk)
            cur = lg.argmax(-1)
        return torch.stack(toks, 1) if toks else None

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
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def byte_classes():
    """tokenizer-derived classes (byte level): cyr = pieces whose first byte (after one leading space) is 0xD0 / 0xD1 (Cyrillic U+0400-047F, whole letters or lead bytes); lat = pieces made of ASCII letters only;
    caps = ASCII-letter pieces of >= 2 letters, all upper case; lower = ASCII-letter pieces with at least one lower-case letter."""
    bd = {v: k for k, v in bytes_to_unicode().items()}
    cyr, lat, caps, low, miss = [], [], [], [], 0
    for i in range(len(tok)):
        t = tok.convert_ids_to_tokens(i)
        try:
            b = bytes(bd[c] for c in t)
        except Exception:
            miss += 1
            continue
        b = b[1:] if b[:1] == b" " else b
        if not b:
            continue
        if b[0] in (0xD0, 0xD1):
            cyr.append(i)
        elif all(65 <= x <= 90 or 97 <= x <= 122 for x in b):
            lat.append(i)
            if len(b) >= 2 and all(65 <= x <= 90 for x in b):
                caps.append(i)
            if any(97 <= x <= 122 for x in b):
                low.append(i)
    return dict(cyr=cyr, lat=lat, caps=caps, lower=low), miss


BC, BC_MISS = byte_classes()
BCT = {k: torch.tensor(v, device=dev) for k, v in BC.items()}
print("byte classes", {k: len(v) for k, v in BC.items()}, "unmapped", BC_MISS, "vocab", len(tok), flush=True)
assert len(BC["cyr"]) >= 100 and len(BC["caps"]) >= 100 and len(BC["lower"]) >= 1000, {k: len(v) for k, v in BC.items()}
R["byte_classes"] = {k: len(v) for k, v in BC.items()}
DIG_SP = len(ids_plain(" 5")) == 1                                            # ' 5' is one token (Olmo) or two (Qwen)
R["digit_space_single_token"] = DIG_SP


def adapt_q(q):
    """cnt, base layout, tokenizers where ' d' is two tokens: the prompt ends with the space and the classes are the bare digits."""
    if q.get("kind") == "cnt" and not a.chat and not DIG_SP:
        q = dict(q)
        q["qb"] = q["qb"] + " "
        q["a"], q["b"] = [q["dig"][0]], [q["dig"][1]]
    return q


def class_sets(q):
    if "_ids" not in q:
        ia_, ib_ = set(fp_ids(q["a"])), set(fp_ids(q["b"]))
        ov = ia_ & ib_
        if ov:
            R["overlap"].append([q["a"][:2], q["b"][:2], sorted(ov)])           # shared first pieces are removed from both sets (logged); an empty set is an error
            ia_, ib_ = ia_ - ov, ib_ - ov
        assert ia_ and ib_, ("empty class set", q["a"][:3], q["b"][:3])
        q["_ids"] = (torch.tensor(sorted(ia_), device=dev), torch.tensor(sorted(ib_), device=dev))
    return q["_ids"]


def readout(lg, q):
    """-> (lm_a, lm_b) per row, [R]."""
    if q.get("cls_a"):
        cm = CLS.class_logmass(lg, IDX)[:, :3]
        return cm[:, LCOL[q["cls_a"]]], cm[:, LCOL[q["cls_b"]]]
    lz = torch.logsumexp(lg, -1)
    if q.get("cls"):
        ia, ib = BCT[q["cls"][0]], BCT[q["cls"][1]]
        return torch.logsumexp(lg[:, ia], -1) - lz, torch.logsumexp(lg[:, ib], -1) - lz
    ia, ib = class_sets(q)
    return torch.logsumexp(lg[:, ia], -1) - lz, torch.logsumexp(lg[:, ib], -1) - lz


def record(run, lg, q, src, gen_n, rows):
    la, lb = readout(lg, q)
    tk = run.decode(lg, gen_n) if gen_n > 0 else None
    texts = [tok.decode(t, skip_special_tokens=True) for t in tk.tolist()] if tk is not None else [""] * run.nrow
    out = {}
    for i, nm in enumerate(rows):
        u = dict(lab=src["lab"], q=q)
        lab = D.gen_label_words(q, texts[i]) if (gen_n > 0 and src["lab"] == "words") else "none"
        out[nm] = [round(float(la[i]), 4), round(float(lb[i]), 4), int(lg[i].argmax()), LAB[lab]]
    return out, texts


# ------------------------------------------------------------------------------------------------------------------ one source
def prep_sources(srcs):
    """phase 1: tokenise, prefill the single-row hosts, keep their (S, conv)."""
    P = []
    for s in srcs:
        pre = (OPEN + s["Pc"]) if a.chat else s["P"]
        ia, n0, nxa = encode(pre, s["Xa"])
        ib, n0b, nxb = encode(pre, s["Xb"])
        assert n0 == n0b and ia[:n0] == ib[:n0], "prefix tokenisation differs between the two renditions"
        ca, cb = prefill(ia, 1), prefill(ib, 1)
        P.append(dict(ia=ia, ib=ib, n0=n0, nxa=nxa, nxb=nxb, Sa=grab(ca), Sb=grab(cb)))
        del ca, cb
    return P


def filler_ids(typ, si, Dn, split):
    if Dn == 0:
        return None
    rng = np.random.default_rng([D.SEED0, 90, D.ALLARMS.index(typ), si, Dn, 0 if split == "pilot" else 1])
    ids = ids_plain(D.filler_text(rng, Dn))
    assert len(ids) >= Dn, (len(ids), Dn)
    return ids[:Dn]


@torch.no_grad()
def run_source(typ, srcs, P, si, dists, split, hostonly=False, gen_n=0):
    s, p = srcs[si], P[si]
    nb = P[s["partner"]]                                                     # placebo: the partner's Xa state (same value role, other content; asserted by the classifier / pilot)
    qs = [adapt_q(q) for q in s["queries"]]
    g = torch.Generator(device=dev)
    g.manual_seed(D.SEED0 * 7 + D.ALLARMS.index(typ) * 1000 + si + (0 if split == "pilot" else 500000 if split == "d2" else 250000))
    Rnd = frob_rand(p["Sa"], p["Sb"], g)
    spanA, spanB = (p["n0"], p["nxa"]), (p["n0"], p["nxb"])
    units = []
    leak_ids = set()                                                         # copy-leak check (text arms): token ids of the carrier sentence(s)
    if typ in ("lang", "scr", "rus", "case", "scr8", "case8"):
        for i in s["K"]:
            leak_ids |= set(ids_plain(" " + s["lines_a"][i])) | set(ids_plain(s["lines_a"][i]))
    for Dn in dists:
        fid = filler_ids(typ, si, Dn, split)
        if hostonly:
            RA = Run(prefill(p["ia"], 1), len(p["ia"]), 1, [], spanA)
            RB = Run(prefill(p["ib"], 1), len(p["ib"]), 1, [], spanB)
            if fid is not None:
                RA.feed(fid); RB.feed(fid)
            runs = [("A", RA, ["host"]), ("B", RB, ["host"])]
            extra = {}
        else:
            ca6 = prefill(p["ia"], 6)
            put(ca6, 1, p["Sb"]); put(ca6, 3, p["Sb"]); put(ca6, 4, nb["Sa"])
            put(ca6, 5, p["Sa"], S_add=[p["Sa"]["S"][k] + Rnd[k] for k in range(len(LIN))])
            RA = Run(ca6, len(p["ia"]), 6, [2, 3], spanA)
            cb4 = prefill(p["ib"], 4)
            put(cb4, 1, p["Sa"]); put(cb4, 3, p["Sa"])
            RB = Run(cb4, len(p["ib"]), 4, [2, 3], spanB)
            if fid is not None:
                RA.feed(fid); RB.feed(fid)
            dn = dn_rows(RA.cache, [1, 5], 0)
            coef = float(np.clip(dn[0] / max(dn[1], 1e-9), 0.25, 16.0))
            c1 = prefill(p["ia"], 1)
            put(c1, 0, p["Sa"], S_add=[p["Sa"]["S"][k] + coef * Rnd[k] for k in range(len(LIN))])
            RM = Run(c1, len(p["ia"]), 1, [], spanA)
            if fid is not None:
                RM.feed(fid)
            runs = [("A", RA, ROWS_A[:6]), ("B", RB, ROWS_B), ("M", RM, ["randn"])]
            extra = dict(dn_sub=round(dn[0], 4), dn_rand=round(dn[1], 4), coef=round(coef, 4))
        for j, q in enumerate(qs):
            u = dict(typ=typ, s=si, j=j, D=Dn, kind=q.get("kind"), **extra)
            qi = ids_plain(qtext(q))
            if leak_ids:
                u["leakA"] = None                                                 # filled after the host row is read (first argmax token in the carrier sentence's tokens)
            for tag, r0, rn in runs:
                r = r0.clone()
                lg = r.feed(qi)
                rec, texts = record(r, lg, q, s, gen_n, rn)
                u[tag] = rec
                if tag == "A" and leak_ids:
                    u["leakA"] = int(rec["host"][2] in leak_ids)
                if gen_n > 0 and tag in ("A", "B") and j < 2:
                    u["txt_" + tag] = [t[:70] for t in texts[:4]]
            units.append(u)
    return units


def encode_stats(P):
    return dict(n_tok_a=[len(p["ia"]) for p in P], span=[p["nxa"] - p["n0"] for p in P])


# ------------------------------------------------------------------------------------------------------------------ identity checks (par mode)
@torch.no_grad()
def identity_checks():
    out = {}
    for typ, Dn in (("sa3", 32), ("lang", 0)):
        srcs = D.sources(typ, "pilot", 0, ns=4, nq=2)
        P = prep_sources(srcs)
        s, p = srcs[0], P[0]
        q = adapt_q(s["queries"][0])
        qi = ids_plain(qtext(q))
        fid = filler_ids(typ, 0, Dn, "pilot")
        spanA = (p["n0"], p["nxa"])
        base = Run(prefill(p["ia"], 3), len(p["ia"]), 3, [], spanA)
        if fid is not None:
            base.feed(fid)
        lg_ones = base.clone().feed(qi)
        # no-mask path
        c0 = prefill(p["ia"], 3)
        x = torch.as_tensor(((fid or []) + qi), device=dev)[None].expand(3, -1).contiguous()
        lg_nomask = m(input_ids=x, past_key_values=c0, use_cache=True, logits_to_keep=1).logits[:, -1].float()
        out[f"allones_mask_vs_nomask_{typ}"] = float((lg_ones - lg_nomask).abs().max())
        # own-state put is a no-op
        c1 = prefill(p["ia"], 3)
        put(c1, 1, p["Sa"])
        r1 = Run(c1, len(p["ia"]), 3, [], spanA)
        if fid is not None:
            r1.feed(fid)
        lg_self = r1.feed(qi)
        out[f"ownstate_vs_untouched_{typ}"] = float((lg_self[1] - lg_ones[1]).abs().max())
        # batch vs single row
        r_single = Run(prefill(p["ia"], 1), len(p["ia"]), 1, [], spanA)
        if fid is not None:
            r_single.feed(fid)
        lg_single = r_single.feed(qi)
        out[f"batch_vs_single_{typ}"] = float((lg_ones[0:1] - lg_single).abs().max())
        # masking and substitution change the logits
        c2 = prefill(p["ia"], 3)
        put(c2, 1, p["Sb"])
        r2 = Run(c2, len(p["ia"]), 3, [2], spanA)
        if fid is not None:
            r2.feed(fid)
        lg2 = r2.feed(qi)
        out[f"mask_changes_logits_{typ}"] = float((lg2[2] - lg2[0]).abs().max())
        out[f"sub_changes_logits_{typ}"] = float((lg2[1] - lg2[0]).abs().max())
        # random control norms (layer-wise, per head)
        g = torch.Generator(device=dev)
        g.manual_seed(1)
        Rnd = frob_rand(p["Sa"], p["Sb"], g)
        err = 0.0
        for k in range(len(LIN)):
            nd = (p["Sb"]["S"][k] - p["Sa"]["S"][k]).flatten(1).norm(dim=1)
            err = max(err, float((Rnd[k].flatten(1).norm(dim=1) - nd).abs().max() / nd.max().clamp_min(1e-12)))
        out[f"rand_norm_relerr_{typ}"] = err
        la, lb = readout(lg_ones, q)
        out[f"mass_max_{typ}"] = float((la.exp() + lb.exp()).max())
        out[f"hide_range_tokens_{typ}"] = int(p["nxa"] - p["n0"])
        if typ == "sa3":
            # mask range sanity: the masked columns are exactly the source span, and the all-rows-hidden-equals-hidden-in-first-row check
            c3 = prefill(p["ia"], 2)
            r3 = Run(c3, len(p["ia"]), 2, [0, 1], spanA)
            if fid is not None:
                r3.feed(fid)
            lg3 = r3.feed(qi)
            out["hidden_rows_agree"] = float((lg3[0] - lg3[1]).abs().max())
    ok = (all(v < 2e-2 for k, v in out.items() if k.startswith(("allones", "ownstate", "batch_vs", "rand_norm", "hidden_rows"))) and
          all(v > 1e-3 for k, v in out.items() if k.startswith(("mask_changes", "sub_changes"))) and all(v <= 1.0001 for k, v in out.items() if k.startswith("mass_max")))
    out["all_identity_pass"] = bool(ok)
    return out


# ------------------------------------------------------------------------------------------------------------------ main
dists = [int(x) for x in a.dists.split(",")]
arms = a.arms.split(",")
variants = json.load(open(a.variants)) if a.variants else {}
if a.mode == "par":
    R["chk"] = identity_checks()
    print(json.dumps(R["chk"]), flush=True)
    R["elapsed_s"] = round(time.time() - t0)
    save()
    sys.exit(0 if R["chk"]["all_identity_pass"] else 3)

split = "pilot" if a.mode == "pilot" else a.mode
gen_n = a.gen if a.gen is not None else (D.GEN_PILOT if a.mode == "pilot" else 0)
# job plan.  pilot: pass 1 = host rows only (8 sources x 2 queries) for every arm and variant; pass 2 = full rows (4 sources x 2 queries) for the arms listed in --full;
# scored draws: the variant of --variants (default v0) of every arm in --arms, NS sources x the arm's queries (sa3: ten), D = 32.
plan = []
if a.mode == "pilot":
    full = a.full.split(",") if a.full else [f"{x}:0" for x in D.ARMS] + [f"{x}:1" for x in ("scr", "rus", "case")]
    for arm in arms:
        plan += [(arm, v, True, 8, 2, dists) for v in range(D.NVAR[arm])]
    plan += [(x.split(":")[0], int(x.split(":")[1]), False, 4, 2, dists) for x in full if x.split(":")[0] in arms]
else:
    for arm in arms:
        plan += [(arm, int(variants.get(arm, 0)), False, a.nsrc, a.nq, dists)]
for (typ, v, hostonly, ns, nq, dd) in plan:
    key = f"{typ}.v{v}" + (".host" if hostonly else (".full" if a.mode == "pilot" else ""))
    if key in R["types"]:
        continue
    srcs = D.sources(typ, split, v, ns=ns, nq=nq)
    P = prep_sources(srcs)
    units = []
    for si in range(len(srcs)):
        units += run_source(typ, srcs, P, si, list(dd), split, hostonly, 0 if hostonly else gen_n)
    R["types"][key] = dict(typ=typ, v=v, split=split, hostonly=hostonly, fmt=("chat" if a.chat else "raw"), n_src=len(srcs), n_q=len(srcs[0]["queries"]), units=units, enc=encode_stats(P),
                           src_ids=[x["id"] for x in srcs])
    print(key, "units", len(units), "sec", round(time.time() - t0), "peakGB", round(torch.cuda.max_memory_allocated() / 1e9, 1), flush=True)
    save()
R["elapsed_s"] = round(time.time() - t0)
R["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
save()
print("done", R["elapsed_s"], flush=True)
