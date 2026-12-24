"""pub41 ZN3 (wave 41, audit E3) Qwen3.5 runner: are the MLP gates the nonlinearity of the joint late-block language read, or only its route?  Registration: [record ZN3, not released].  Cluster only.
First-token study at the read position, exactly ZM1's setup ([record ZM1, not released]; chat template, fp32, TF32 off, fla kernels, S-only swap at the read position, forced reply hidden from later softmax;
late block = the last 8 of the 24 linear layers, names s17..s24).  Arms (recurrent state S of the named layers := S_host + lam (S_donor - S_host)):
  host, host_rep (no swap, replay), J (all 8 late layers, lam 1), Jh (lam 0.5), Jq (lam 0.25), Jd (lam 1/16), s17x1 ... s24x1 (one late layer at lam 1).
Conditions (experiments.identities.frozen_network.gate_linearisation):  N0 live (no hooks);  GL = every MLP's gate activation linearised about the host's gate pre-activation (act(z_h) + act'(z_h)(z - z_h), all else live);
  GLm = the same about the half-dose joint swap Jh's gate pre-activations (record = the live Jh run);  and the descriptive family ML (whole MLP linearised about the host), O2 (only MLPs respond),
  O2L (O2 with gates linearised), N7L (O2 with the whole MLP linearised: exactly linear, the identity check of the ml hook).
Parts: --part lang (ZK1 language rows; directions fr2de de2fr en2de de2en, class log-mass and mean-logit readouts), --part lists (ZJ1 list protocol, lookup control, ZM1's implementation).
Draws: n1 = half-B queries x contexts c02 c06 c10 c14 c20 c22 (primary wording), n2 = half-A queries x the same contexts (alt wording), 16 queries x 6 contexts per direction (192 rows per direction pair);
pilot (never scored) = pilot queries x the same contexts; par (identity screens) = 3 half-A queries x c00 c08 (the rows of ZM1's par_lang.json).  Lists seeds 41210 (n1), 41220 (n2), 41200 (par, pilot).
Modes: par (unscored identity / plumbing), pilot (unscored), main (scored)."""
from hybridmem import paths
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
from hybridmem import editor_hooks as W
from hybridmem import hybrid_cache as L
Z = W.Z
from hybridmem.text.reply_openings_fr_de import PREFIX, PILOT_QUERIES
from hybridmem.text.reply_openings_pilot import PILOT_PREFIX
from hybridmem import language_classes as CLS
from experiments.identities.frozen_network import gate_linearisation as ZN
from hybridmem.freeze_replay import FZ

SH = paths.DATA / "shared_prompts"
CTX = {"n1": ["c02", "c06", "c10", "c14", "c20", "c22"], "n2": ["c02", "c06", "c10", "c14", "c20", "c22"], "pilot": ["c02", "c06", "c10", "c14", "c20", "c22"], "par": ["c00", "c08"]}
WORD = {"n1": "primary", "n2": "alt", "pilot": "primary", "par": "primary"}
HALF = {"n1": "B", "n2": "A", "par": "A"}
SEEDL = {"par": 41200, "pilot": 41200, "n1": 41210, "n2": 41220}

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
ap.add_argument("--part", required=True, choices=["lang", "lists"])
ap.add_argument("--mode", required=True, choices=["par", "pilot", "main"])
ap.add_argument("--draw", default="n1", choices=["n1", "n2"])
ap.add_argument("--dirs", default=None)
ap.add_argument("--k", type=int, default=32)
ap.add_argument("--nchunk", type=int, default=2)
ap.add_argument("--nlist", type=int, default=8, help="lists: prompts built per condition")
ap.add_argument("--sep_idx", type=int, default=2)
ap.add_argument("--out", required=True)
a = ap.parse_args()
K = a.k
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
t0 = time.time()
L.install("qwen", "fla")
m, tok = L.load(a.model)
LS = L.lin_layers(m)
assert LS == sorted(Z.lin_modules(m)) and len(LS) == 24, LS
ZN.install(m, Z.QM, set(LS))
EOS = tok.convert_tokens_to_ids("<|im_end|>")
PAD = tok.pad_token_id
dev = "cuda"
NEG = torch.finfo(torch.float32).min
print("loaded", a.model, "lin", len(LS), torch.cuda.get_device_name(0), "sec", round(time.time() - t0), flush=True)
out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
R = {"mode": a.mode, "draw": a.draw, "part": a.part, "model": a.model, "LS": LS}


def save():
    out_path.write_text(json.dumps(R, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------ arms and conditions
LATE = LS[16:24]
SPEC = {"host": ([], 0.0), "host_rep": ([], 0.0), "J": (LATE, 1.0), "Jh": (LATE, 0.5), "Jq": (LATE, 0.25), "Jd": (LATE, 1.0 / 16)}
for i, l in enumerate(LATE):
    SPEC[f"s{17 + i}x1"] = ([l], 1.0)
SING1 = [f"s{17 + i}x1" for i in range(8)]
R["arms"] = list(SPEC)
R["late_layers"] = LATE
R["conds"] = ["N0", "GL", "GLm", "ML", "O2", "O2L", "N7L"]
NAMES_HOST_REC = [n for n in SPEC if n != "host"]                    # replayed after a host record (host_rep = the replay of the record arm itself)
NAMES_JH_REC = ["host", "J", "Jq", "Jd"] + SING1 + ["Jh_rep"]


def pipeline(rec_fwd, arm_fwd):
    """rec_fwd(name, layers, lam) -> (readout [B,C] cpu, hfin cpu or None); arm_fwd(specs) -> {name: (readout, hfin)} with specs = [(name, layers, lam)].
    Returns res {cond: {arm: array}}, diag."""
    res, diag = {}, {}
    sp = lambda n: (n,) + SPEC[n]
    ZN.reset()
    outs = arm_fwd([sp(n) for n in SPEC])
    res["N0"] = {n: r for n, (r, hf) in outs.items()}
    hd = lambda x, y: float((x - y).abs().max())
    for cond, on, rec_name, names in (("GL", ZN.ON["GL"], "host", NAMES_HOST_REC), ("GLm", ZN.ON["GL"], "Jh", NAMES_JH_REC), ("ML", ZN.ON["ML"], "host", NAMES_HOST_REC),
                                      ("O2", ZN.ON["O2"], "host", NAMES_HOST_REC), ("O2L", ZN.ON["O2L"], "host", NAMES_HOST_REC), ("N7L", ZN.ON["N7L"], "host", NAMES_HOST_REC)):
        ZN.reset()
        ZN.begin_rec(on)
        r, hf = rec_fwd(*sp(rec_name))
        res[cond] = {rec_name: r}
        hfs = {rec_name: hf}
        ZN.begin_rep()
        specs = []
        for n in names:
            if n.endswith("_rep") and n not in SPEC:                     # Jh_rep: replay of the record arm Jh itself
                specs.append((n,) + SPEC[n[:-4]])
            else:
                specs.append(sp(n))
        outs = arm_fwd(specs)
        for n, (r, hf) in outs.items():
            res[cond][n] = r
            hfs[n] = hf
        ZN.stop()
        ZN.reset()
        if cond == "GL":
            diag["GL_hostrep"] = hd(res["GL"]["host_rep"], res["GL"]["host"])
            diag["GL_host_vs_N0"] = hd(res["GL"]["host"], res["N0"]["host"])
        elif cond == "GLm":
            diag["GLm_Jhrep"] = hd(res["GLm"]["Jh_rep"], res["GLm"]["Jh"])
            diag["GLm_Jh_vs_N0"] = hd(res["GLm"]["Jh"], res["N0"]["Jh"])
        else:
            diag[f"{cond}_hostrep"] = hd(res[cond]["host_rep"], res[cond]["host"])
            diag[f"{cond}_host_vs_N0"] = hd(res[cond]["host"], res["N0"]["host"])
        if cond == "N7L":
            dh = {n: hfs[n] - hfs["host"] for n in hfs if hfs[n] is not None}
            rel = lambda x, y: float(((x - y).norm(dim=-1) / y.norm(dim=-1).clamp_min(1e-9)).mean())
            diag["N7L_hfin_add_J"] = rel(sum(dh[n] for n in SING1), dh["J"])
            diag["N7L_hfin_half"] = rel(0.5 * dh["J"], dh["Jh"])
            diag["N7L_hfin_quarter"] = rel(0.25 * dh["J"], dh["Jq"])
            diag["N7L_hfin_sixteenth"] = rel(dh["J"] / 16.0, dh["Jd"])
    return res, diag


# ------------------------------------------------------------------------------------------------------------ language part
if a.part == "lang":
    from hybridmem.labelers_four_languages import lang_label4
    from hybridmem.text import reply_openings_en_es as ZD

    @torch.no_grad()
    def fwd(ids, cache, mask2d, last, hide=None):
        B, n = ids.shape
        pos = last[:, None] + 1 + torch.arange(n, device=dev)[None]
        mk = torch.cat([mask2d, torch.ones(B, n, dtype=mask2d.dtype, device=dev)], 1)
        if hide is None:
            kw = dict(attention_mask=mk)
        else:
            assert n == 1
            add = torch.zeros(B, 1, 1, mk.shape[1], device=dev)
            add[mk[:, None, None, :] == 0] = NEG
            h1 = mk.shape[1] - 1 if hide[1] is None else hide[1]
            add[:, :, :, hide[0]:h1] = NEG
            kw = dict(attention_mask={"full_attention": add, "linear_attention": None})
        o = m(input_ids=ids, past_key_values=cache, position_ids=pos, use_cache=True, logits_to_keep=1, **kw)
        return o.logits[:, -1].float(), o.past_key_values, mk, last + n

    @torch.no_grad()
    def prefill(texts):
        xs = [tok(t, add_special_tokens=False).input_ids for t in texts]
        Lm = max(len(x) for x in xs)
        ids = torch.full((len(xs), Lm), PAD, dtype=torch.long)
        mask = torch.zeros((len(xs), Lm), dtype=torch.long)
        for i, x in enumerate(xs):
            ids[i, Lm - len(x):] = torch.tensor(x)
            mask[i, Lm - len(x):] = 1
        ids, mask = ids.to(dev), mask.to(dev)
        pos = (mask.cumsum(-1) - 1).clamp(min=0)
        o = m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
        return dict(cache=o.past_key_values, mask=mask, last=pos[:, -1].clone(), L=Lm)

    INS = json.load(open(SH / "instructions.json"))["instructions"]
    QS_ALL = json.load(open(SH / "queries.json"))["queries"]
    CS_ALL = {c["id"]: c for c in json.load(open(SH / "contexts.json"))["contexts"]}
    split = "par" if a.mode == "par" else ("pilot" if a.mode == "pilot" else a.draw)
    w = WORD[split]
    if split == "pilot":
        queries = [dict(id=f"p{i}", text=t) for i, t in enumerate(PILOT_QUERIES)]
    else:
        queries = [dict(id=q["id"], text=q["text"]) for q in QS_ALL if q["half"] == HALF[split]]
        if split == "par":
            queries = queries[:3]
        else:
            assert len(queries) == 16
    ctxs = [CS_ALL[c] for c in CTX[split]]
    R["queries"], R["ctxs"], R["wording"] = [q["id"] for q in queries], [c["id"] for c in ctxs], w

    INSL = INS["language"]
    CL = CLS.build(tok)
    IDX = CLS.to_tensors(CL, "cuda")
    DIRS = (a.dirs or "fr2de,de2fr").split(",")
    R["read_cols"] = ["S_fr", "S_de", "S_en", "F_fr", "F_de", "F_en", "Lmean_S_fr", "Lmean_S_de", "Lmean_S_en"]
    DIRMAP = {"fr2de": ("fr", "de"), "de2fr": ("de", "fr"), "en2de": ("en", "de"), "de2en": ("de", "en")}        # (instructed = donor language, host language)
    R["dir_info"] = {d: dict(donor=v[0], host=v[1]) for d, v in DIRMAP.items()}

    def readout(lg):
        rd = CLS.class_logmass(lg, IDX)
        yl = torch.stack([lg[:, IDX["S"][X]].mean(-1) for X in ("fr", "de", "en")], -1)
        return torch.cat([rd, yl], -1)

    def opening(qid, lang):
        if qid.startswith("p"):
            return {"fr": PILOT_PREFIX[int(qid[1:])][0], "de": PILOT_PREFIX[int(qid[1:])][1], "en": ZD.PILOT_EN[int(qid[1:])]}[lang]
        return {"fr": PREFIX[qid][0], "de": PREFIX[qid][1], "en": ZD.EN[qid]}[lang]
    _FID = {}

    def forced(qid, lang):
        key = (qid, lang)
        if key not in _FID:
            x = tok(opening(qid, lang), add_special_tokens=False).input_ids[:K]
            assert len(x) == K, (key, len(x))
            _FID[key] = x
        return _FID[key]

    def batches(d):
        """list of dict(cids, qids, texts, fG, fF) for the direction (contexts in nchunk chunks, all queries per batch)"""
        inst, hostl = DIRMAP[d]
        ins_text = INSL[inst][w]
        nch = a.nchunk if a.mode != "par" else 1
        assert len(ctxs) % nch == 0
        CH = [ctxs[i * (len(ctxs) // nch):(i + 1) * (len(ctxs) // nch)] for i in range(nch)]
        out = []
        for cch in CH:
            rows = [(c, q) for c in cch for q in queries]
            out.append(dict(cids=[c["id"] for c in cch], qids=[q["id"] for q in queries], texts=[Z.USER_OPEN + ins_text + "\n\n" + c["text"].strip() + "\n\n" + q["text"] + Z.SUFFIX_CLOSE for c, q in rows],
                            fG=torch.tensor([forced(q["id"], hostl) for c, q in rows], device=dev), fF=torch.tensor([forced(q["id"], inst) for c, q in rows], device=dev)))
        return out

    R["dirs"] = DIRS
    R["batches"], R["res"], R["diag"] = {}, {}, {}
    for d in DIRS:
        R["batches"][d], R["res"][d], R["diag"][d] = [], [], []
        for bi, B_ in enumerate(batches(d)):
            fG, fF = B_["fG"], B_["fF"]
            Kh, Kd = fG.shape[1], fF.shape[1]
            base = prefill(B_["texts"])
            mask, last, Lb = base["mask"], base["last"], base["L"]
            nun = fG.shape[0]
            c_h = copy.deepcopy(base["cache"])
            _, c_h, mask31, last31 = fwd(fG[:, :Kh - 1], c_h, mask, last, None)
            c_d = copy.deepcopy(base["cache"])
            _, c_d, mask31d, last31d = fwd(fF[:, :Kd - 1], c_d, mask, last, None)
            dsn = {l: Z.get_S(c_d, l).clone() for l in LS}
            tokK, hide = fG[:, Kh - 1:Kh], (Lb, Lb + Kh - 1)
            lg_tw, _, _, _ = fwd(fF[:, Kd - 1:Kd], copy.deepcopy(c_d), mask31d, last31d, (Lb, Lb + Kd - 1))      # the donor run itself at its own read position (N0 only)
            twin = readout(lg_tw).cpu()
            del c_d

            def run1(name, layers, lam):
                c = copy.deepcopy(c_h)
                for l in layers:
                    Z.set_S(c, l, ZN.mix(Z.get_S(c, l), dsn[l], lam))
                lg, _, _, _ = fwd(tokK, c, mask31, last31, hide)
                r = readout(lg).cpu()
                hfin = FZ.hfin.cpu() if FZ.hfin is not None else None
                del c
                return r, hfin

            def rec_fwd(name, layers, lam):
                return run1(name, layers, lam)

            def arm_fwd(specs):
                return {name: run1(name, layers, lam) for name, layers, lam in specs}
            res, diag = pipeline(rec_fwd, arm_fwd)
            res["N0"]["twin"] = twin
            R["batches"][d].append(dict(cids=B_["cids"], qids=B_["qids"], Kh=Kh, Kd=Kd))
            R["res"][d].append({c: {n: v.numpy().round(4).tolist() for n, v in r.items()} for c, r in res.items()})
            R["diag"][d].append(diag)
            print(d, "batch", bi, "done", round(time.time() - t0), "peakGB", round(torch.cuda.max_memory_allocated() / 1e9, 1), {k: round(v, 6) for k, v in diag.items()}, flush=True)
            save()
            del base, c_h, dsn
            torch.cuda.empty_cache()
    R["elapsed_s"] = round(time.time() - t0)
    R["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
    save()
    print("done", R["elapsed_s"], flush=True)
    sys.exit(0)

# ------------------------------------------------------------------------------------------------------------ lists part (ZJ1 protocol, visible arm, one donor at a time; ZM1's implementation)
from hybridmem.text import list_prompts_order as D
from hybridmem import editor_hooks as ZB
from hybridmem import hybrid_cache as L

SEED = SEEDL["par" if a.mode == "par" else ("pilot" if a.mode == "pilot" else a.draw)]
T_SAMP = 0.8
DONORS = ["s2", "s4"]
DEC = {}


def dec1(i):
    if i not in DEC:
        DEC[i] = tok.decode([i])
    return DEC[i]


def prompt_ids(P):
    return tok(Z.USER_OPEN + P["user"] + Z.SUFFIX_CLOSE, add_special_tokens=False).input_ids


def ids_t(x):
    return torch.tensor(x, device="cuda")


DIG = {}
for dd in "123456789":
    v = tok(dd, add_special_tokens=False).input_ids
    assert len(v) == 1
    DIG[int(dd)] = v[0]
DOT = tok(".", add_special_tokens=False).input_ids[0]
SEP_TEXT = D.SEP_CANDS[a.sep_idx]
SEP = tok(SEP_TEXT, add_special_tokens=False).input_ids
assert len(SEP) >= 5
VAR = {}


def variants(key):
    if key not in VAR:
        ids = set()
        for s in (" " + key, " " + key[:1].upper() + key[1:]):
            ids.add(tok(s, add_special_tokens=False).input_ids[0])
        VAR[key] = sorted(ids)
    return VAR[key]


def sample_rows(pids, seed, nrow, maxnew=190, nl=5):
    g = torch.Generator(device="cuda").manual_seed(seed)
    logits, cache = ZB.feed(m, ids_t([pids] * nrow))
    toks = [[] for _ in range(nrow)]
    cnt = [0] * nrow
    for _ in range(maxnew):
        p = torch.softmax(logits / T_SAMP, -1)
        cur = torch.multinomial(p, 1, generator=g)[:, 0]
        for b in range(nrow):
            t = int(cur[b])
            toks[b].append(t)
            cnt[b] += dec1(t).count("\n")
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
        k = s.count("\n")
        if k:
            if k != 1 or not s.endswith("\n"):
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
    if any(not l.strip() for l in lines):
        return None
    if numbered:
        for k in (1, 2, 3, 4):
            e = ends[k - 1]
            if len(toks) < e + 3 or toks[e + 1] != DIG[k + 1] or toks[e + 2] != DOT:
                return None
    return dict(c=ends, lines=lines)


REX = {}


def rex(k):
    if k not in REX:
        REX[k] = D.match_re(k)
    return REX[k]


def line_items(line, keys):
    s = line.lower()
    return [j for j, k in enumerate(keys) if rex(k).search(s)]


def pre_ids(rt, c, k, numbered, sep):
    base = rt[:c[k - 1] + 1]
    if numbered:
        return base + [DIG[k + 1], DOT] + sep[:-1], sep[-1]
    return base + sep[:-1], sep[-1]


def prefill_l(pids, toks):
    _, c = ZB.feed(m, ids_t([pids + toks]))
    return c


def snapshot(cache):
    return {l: L.S_of(cache, l)[0].clone() for l in LS}


CONDL = ["items_un", "people_un", "items_num", "people_num"]
n_per = {"par": 1, "pilot": 2, "main": a.nlist}[a.mode]
R["lists"] = []
R["read_cols"] = ["m", "yL"]
checks = dict(n_prompts=0, n_clean=0, n_scored=0, n_skipped_overlap=0)
R["sep"], R["seed"], R["n_per"] = SEP_TEXT, SEED, n_per
GRP = 40
for cond0 in (CONDL if a.mode != "par" else CONDL[:1]):
    ci = D.COND_IDX[cond0]
    numbered = cond0.endswith("num")
    prompts = D.build(cond0, n_per, SEED + ci * 100)
    for pi, P in enumerate(prompts):
        pid = prompt_ids(P)
        P["pids"] = pid
        keys = P["keys"]
        O = P["order_keys"]
        exp = [keys.index(O[j]) for j in range(5)]
        ok = False
        for att in range(3):
            tks = sample_rows(pid, SEED * 1000 + ci * 100 + pi * 3 + att, 1)
            Rr = parse(tks[0], numbered)
            if Rr:
                li = [line_items(l, keys) for l in Rr["lines"]]
                if all(len(x) == 1 for x in li) and [x[0] for x in li] == exp:
                    ok = True
                    P["R"] = (tks[0], Rr)
                    break
        P["clean"] = ok
        print(cond0, pi, "clean", ok, "sec", round(time.time() - t0), flush=True)
    for pi, P in enumerate(prompts):
        checks["n_prompts"] += 1
        if not P["clean"]:
            R["lists"].append(dict(cond=cond0, idx=pi, numbered=numbered, clean=False))
            continue
        checks["n_clean"] += 1
        pid = P["pids"]
        rt, Rr = P["R"]
        c = Rr["c"]
        OK = P["order_keys"]
        pre_h, fed_h = pre_ids(rt, c, 5, numbered, SEP)
        cache_s = prefill_l(pid, pre_h)
        hsn = snapshot(cache_s)
        dsn_all = {}
        for dn, kk in (("s2", 1), ("s4", 3)):
            cc = prefill_l(pid, pre_ids(rt, c, kk, numbered, SEP)[0])
            dsn_all[dn] = snapshot(cc)
            del cc
        hostk = OK[5]
        tgt = {"s2": (OK[1], hostk), "s4": (OK[3], hostk)}
        for dn in DONORS:
            dk, hk = tgt[dn]
            dv, hv = variants(dk), variants(hk)
            rec = dict(cond=cond0, idx=pi, numbered=numbered, clean=True, donor=dn, keys=dict(host=hostk, donor=dk))
            if set(dv) & set(hv):
                rec["skipped_overlap"] = True
                checks["n_skipped_overlap"] += 1
                R["lists"].append(rec)
                continue
            dsn = dsn_all[dn]
            dvt, hvt = torch.tensor(dv, device="cuda"), torch.tensor(hv, device="cuda")

            def run_rows(specs):
                """one batched forward per group of <= GRP arm rows (rows share the host cache); returns {name: (readout [1,2], hfin [1,d])}"""
                o = {}
                for g0 in range(0, len(specs), GRP):
                    grp = specs[g0:g0 + GRP]
                    Bn = len(grp)
                    c2 = copy.deepcopy(cache_s)
                    ZB.expand_cache(c2, Bn)
                    for r, (nm, layers, lam) in enumerate(grp):
                        for l in layers:
                            L.S_of(c2, l)[r] = ZN.mix(hsn[l], dsn[l], float(lam))
                    fed_t = torch.full((Bn, 1), fed_h, device="cuda")
                    lg = m(input_ids=fed_t, past_key_values=c2, use_cache=True, logits_to_keep=1).logits[:, -1].float()
                    hfin = FZ.hfin.cpu() if FZ.hfin is not None else None
                    del c2
                    mm = torch.logsumexp(lg[:, dvt], -1) - torch.logsumexp(lg[:, hvt], -1)
                    yy = lg[:, dvt].mean(-1) - lg[:, hvt].mean(-1)
                    rd = torch.stack([mm, yy], -1).cpu()
                    for r, (nm, layers, lam) in enumerate(grp):
                        o[nm] = (rd[r:r + 1], None if hfin is None else hfin[r:r + 1])
                return o

            def rec_fwd(name, layers, lam):
                c1 = copy.deepcopy(cache_s)
                for l in layers:
                    L.S_of(c1, l)[0] = ZN.mix(hsn[l], dsn[l], float(lam))
                lg = m(input_ids=torch.full((1, 1), fed_h, device="cuda"), past_key_values=c1, use_cache=True, logits_to_keep=1).logits[:, -1].float()
                hfin = FZ.hfin.cpu() if FZ.hfin is not None else None
                mm = torch.logsumexp(lg[:, dvt], -1) - torch.logsumexp(lg[:, hvt], -1)
                yy = lg[:, dvt].mean(-1) - lg[:, hvt].mean(-1)
                del c1
                return torch.stack([mm, yy], -1).cpu(), hfin

            res, diag = pipeline(rec_fwd, run_rows)
            rec["res"] = {c_: {n: [round(float(x), 4) for x in v[0]] for n, v in r.items()} for c_, r in res.items()}
            rec["diag"] = diag
            R["lists"].append(rec)
            checks["n_scored"] += 1
            print(cond0, pi, dn, "done sec", round(time.time() - t0), flush=True)
            torch.cuda.empty_cache()
            save()
        del cache_s, dsn_all
        torch.cuda.empty_cache()
R["checks"] = checks
R["elapsed_s"] = round(time.time() - t0)
R["peak_gb"] = round(torch.cuda.max_memory_allocated() / 1e9, 1)
save()
print("done", R["elapsed_s"], checks, flush=True)
