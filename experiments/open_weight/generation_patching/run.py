"""H2H (wave 44): Afendulev et al. arms (zero-state = kv-only, split-prefill rec-only) beside real-state replacement, state-only and conv-only swaps and matched random controls,
language and persona, generated-text readouts, Qwen3.5-4B / 9B and Olmo-Hybrid-Instruct-SFT-7B.  Registration: [record h2h, not released].  Cluster only.
Plumbing copied from pub35_zh3_lang.py (left-padded prefill with 2-d mask and explicit positions; cache = HF plain recurrent_states / conv_states).
A batch = one question shared by all rows; rows = items (context pairs).  For every row four contexts are prefilled (host H, donor D, neutral N, placebo P) and the host's
cache is edited (S and / or conv window of the 24 linear layers) before the query chunk (question + assistant opener) is fed in one multi-token call; 48 / 64 greedy tokens decoded.
Arms: full, Nrun, zeroSC / zeroS / zeroC (Afendulev kv-only and its halves), rec (Afendulev rec-only: all context columns masked, positions restart at 0),
NSC / NS / NC (real state of the neutral context), DSC / DS / DC (donor), PSC (same instruction, different content), rN_* and rD_* (host + random delta of the norm of the N - H / D - H delta).
Modes: par (identity / carry checks, 2 rows), pilot, d1, d2."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L
from hybridmem import generation_tasks as D
Z = L.Z

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--mode", required=True, choices=["par", "pilot", "d1", "d2"])
ap.add_argument("--tasks", default="lang,pers")
ap.add_argument("--nlang", type=int, default=20)
ap.add_argument("--keep", default=None, help="keep_<tag>.json from the pilot analysis (Addendum A1): persona items restricted to the kept personas, donors drawn from the kept set")
ap.add_argument("--out", required=True)
a = ap.parse_args()
t0 = time.time()
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
FAM = L.family(a.model)
L.install(FAM, "fla")
m, tok = L.load(a.model)
LS = L.lin_layers(m)
dev = "cuda"
if FAM == "qwen":
    OPEN, CLOSE = Z.USER_OPEN, Z.SUFFIX_CLOSE
else:
    _s = tok.apply_chat_template([{"role": "user", "content": "@@@"}], tokenize=False, add_generation_prompt=True)
    OPEN, CLOSE = _s.split("@@@")
EOS = {tok.eos_token_id}
for t in ("<|im_end|>", "<|endoftext|>"):
    i = tok.convert_tokens_to_ids(t)
    if i is not None and i != tok.unk_token_id:
        EOS.add(i)
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
NEG = torch.finfo(torch.float32).min
print("loaded", a.model, FAM, "lin", len(LS), torch.cuda.get_device_name(0), "sec", round(time.time() - t0), "EOS", sorted(EOS), flush=True)
out_path = Path(a.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
R = {"mode": a.mode, "model": a.model, "family": FAM, "open": OPEN, "close": CLOSE, "tasks": {}}
SPLIT = "pilot" if a.mode in ("par", "pilot") else a.mode
SEED = {"pilot": 44100, "d1": 44110, "d2": 44120}[SPLIT]


def save():
    out_path.write_text(json.dumps(R, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------------------ plumbing (as ZH3)
@torch.no_grad()
def prefill(texts):
    id_lists = [tok(OPEN + t, add_special_tokens=False).input_ids for t in texts]
    Lm = max(len(x) for x in id_lists)
    ids = torch.full((len(id_lists), Lm), PAD, dtype=torch.long)
    mask = torch.zeros((len(id_lists), Lm), dtype=torch.long)
    for i, x in enumerate(id_lists):
        ids[i, Lm - len(x):] = torch.tensor(x)
        mask[i, Lm - len(x):] = 1
    ids, mask = ids.to(dev), mask.to(dev)
    pos = (mask.cumsum(-1) - 1).clamp(min=0)
    o = m(input_ids=ids, attention_mask=mask, position_ids=pos, use_cache=True, logits_to_keep=1)
    return dict(cache=o.past_key_values, mask=mask, last=pos[:, -1].clone(), L=Lm, n=[len(x) for x in id_lists])


@torch.no_grad()
def fwd(ids, cache, mask2d, last):
    B, n = ids.shape
    pos = last[:, None] + 1 + torch.arange(n, device=dev)[None]
    mk = torch.cat([mask2d, torch.ones(B, n, dtype=mask2d.dtype, device=dev)], 1)
    o = m(input_ids=ids, past_key_values=cache, position_ids=pos, attention_mask=mk, use_cache=True, logits_to_keep=1)
    return o.logits[:, -1].float(), o.past_key_values, mk, last + n


def query_ids(q, B):
    ids = tok(q + CLOSE, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
    return ids.expand(B, -1)


@torch.no_grad()
def run(base, qids, ncont, edit=None, mask_ctx=False, restart=False, gen=True):
    """base = host prefill (cache copied); edit(cache) mutates S / conv in place; mask_ctx hides every context column (split-prefill rec-only), restart sets query positions to start at 0."""
    cache = copy.deepcopy(base["cache"])
    if edit is not None:
        edit(cache)
    mask = torch.zeros_like(base["mask"]) if mask_ctx else base["mask"]
    last = torch.full_like(base["last"], -1) if restart else base["last"]
    lg, cache, mask, last = fwd(qids, cache, mask, last)
    first = lg.clone()
    if not gen:
        return first, None
    cur = lg.argmax(-1)
    toks, done = [], torch.zeros_like(cur, dtype=torch.bool)
    for _ in range(ncont):
        toks.append(cur)
        for e in EOS:
            done |= cur == e
        if bool(done.all()):
            break
        lg, cache, mask, last = fwd(cur[:, None], cache, mask, last)
        cur = lg.argmax(-1)
    out = torch.stack(toks, 1).cpu().tolist()
    texts = []
    for r in out:
        cut = len(r)
        for k, t in enumerate(r):
            if t in EOS:
                cut = k
                break
        texts.append(tok.decode(r[:cut], skip_special_tokens=True))
    return first, texts


def S_(c, l):
    return L.S_of(c, l)


def C_(c, l):
    return L.C_of(c, l)


def put(op, donor_cache):
    """op in {S, C, SC}: write the donor's S and / or conv window into the host cache (all linear layers)."""
    def f(c):
        for l in LS:
            if "S" in op:
                L.set_S(c, l, S_(donor_cache, l).clone())
            if "C" in op:
                C_(c, l).copy_(C_(donor_cache, l))
    return f


def zero(op):
    def f(c):
        for l in LS:
            if "S" in op:
                L.set_S(c, l, torch.zeros_like(S_(c, l)))
            if "C" in op:
                C_(c, l).zero_()
    return f


def randp(op, donor_cache, seed, scale=1.0):
    """host + random delta with the per-head Frobenius norm of the S delta (donor - host) / the per-(row, channel) norm of the conv delta, times `scale` (1.0 in the registered arms; 0.3 / 0.1 in Addendum A1)."""
    def f(c):
        g = torch.Generator(device=dev).manual_seed(seed)
        for l in LS:
            if "S" in op:
                SH, SD = S_(c, l), S_(donor_cache, l)
                d = (SD - SH).float()
                z = torch.randn(d.shape, device=dev, generator=g)
                z = z / z.flatten(-2).norm(dim=-1)[..., None, None].clamp_min(1e-12) * d.flatten(-2).norm(dim=-1)[..., None, None] * scale
                L.set_S(c, l, (SH.float() + z).to(SH.dtype))
            if "C" in op:
                CH, CD = C_(c, l), C_(donor_cache, l)
                d = (CD - CH).float()
                z = torch.randn(d.shape, device=dev, generator=g)
                z = z / z.norm(dim=-1, keepdim=True).clamp_min(1e-12) * d.norm(dim=-1, keepdim=True) * scale
                CH.copy_((CH.float() + z).to(CH.dtype))
    return f


ARMS = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC", "rN_S", "rN_C", "rD_SC", "rD_S", "rD_C"]    # registered (par and pilot)
ARMS_SCORED = ["full", "Nrun", "zeroSC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC", "rN_S", "rN_C", "rN_SC03", "rN_SC01"]       # Addendum A1 (d1, d2)


def do_batch(texts, q, ncont, arms, sd):
    """texts: dict of lists tH, tD, tN, tP (one entry per row).  Returns {arm: [text per row]}, check dict."""
    B = len(texts["tH"])
    H, Dn, N, P = (prefill(texts[k]) for k in ("tH", "tD", "tN", "tP"))
    qids = query_ids(q, B)
    out, chk = {}, {}
    f_full, _ = run(H, qids, 0, gen=False)
    f_own, _ = run(H, qids, 0, edit=put("SC", H["cache"]), gen=False)
    f_zero, _ = run(H, qids, 0, edit=zero("SC"), gen=False)
    f_rec, _ = run(H, qids, 0, mask_ctx=True, restart=True, gen=False)
    f_rec0, _ = run(H, qids, 0, edit=zero("SC"), mask_ctx=True, restart=True, gen=False)
    f_N, _ = run(H, qids, 0, edit=put("SC", N["cache"]), gen=False)
    mx = lambda x, y: (x - y).abs().max(-1).values.cpu().tolist()
    chk = dict(own_vs_full=mx(f_own, f_full), zero_vs_full=mx(f_zero, f_full), rec_vs_rec0=mx(f_rec, f_rec0), rec_vs_full=mx(f_rec, f_full), NSC_vs_full=mx(f_N, f_full))
    spec = {
        "full": dict(), "zeroSC": dict(edit=zero("SC")), "zeroS": dict(edit=zero("S")), "zeroC": dict(edit=zero("C")),
        "rec": dict(mask_ctx=True, restart=True),
        "NSC": dict(edit=put("SC", N["cache"])), "NS": dict(edit=put("S", N["cache"])), "NC": dict(edit=put("C", N["cache"])),
        "DSC": dict(edit=put("SC", Dn["cache"])), "DS": dict(edit=put("S", Dn["cache"])), "DC": dict(edit=put("C", Dn["cache"])),
        "PSC": dict(edit=put("SC", P["cache"])),
        "rN_SC": dict(edit=randp("SC", N["cache"], sd + 1)), "rN_S": dict(edit=randp("S", N["cache"], sd + 2)), "rN_C": dict(edit=randp("C", N["cache"], sd + 3)),
        "rN_SC03": dict(edit=randp("SC", N["cache"], sd + 7, 0.3)), "rN_SC01": dict(edit=randp("SC", N["cache"], sd + 8, 0.1)),
        "rD_SC": dict(edit=randp("SC", Dn["cache"], sd + 4)), "rD_S": dict(edit=randp("S", Dn["cache"], sd + 5)), "rD_C": dict(edit=randp("C", Dn["cache"], sd + 6)),
    }
    for arm in arms:
        if arm == "Nrun":
            _, tx = run(N, qids, ncont)
        else:
            _, tx = run(H, qids, ncont, **spec[arm])
        out[arm] = tx
    return out, chk


def task_lang(arms, ncont, nitems, qs):
    items = D.lang_items(SPLIT, nitems)
    res = dict(items=[dict(item=x["item"], host=x["host"], donor=x["donor"]) for x in items], q=qs, batches=[], checks=[])
    for qi, q in enumerate(qs):
        texts = {k: [x[k] for x in items] for k in ("tH", "tD", "tN", "tP")}
        o, chk = do_batch(texts, q, ncont, arms, SEED + 10 * qi)
        res["batches"].append(o)
        res["checks"].append(chk)
        print("lang q", qi, "sec", round(time.time() - t0), flush=True)
        R["tasks"]["lang"] = res
        save()
    return res


def task_pers(arms, ncont, qs, keep=None):
    items = [x for x in D.pers_items(SPLIT) if keep is None or x["host"] in keep]
    n = len(items)
    res = dict(items=[dict(item=x["item"], host=x["host"]) for x in items], q=qs, donors=[], batches=[], checks=[])
    for qi, q in enumerate(qs):
        dn = [items[(i + 1 + qi) % n]["host"] for i in range(n)] if keep is not None else [D.PNAMES[(i + 1 + qi) % n] for i in range(n)]
        rows = [D.pers_texts(x["host"], dn[i]) for i, x in enumerate(items)]
        texts = {k: [r[k] for r in rows] for k in ("tH", "tD", "tN", "tP")}
        o, chk = do_batch(texts, q, ncont, arms, SEED + 10 * qi + 5)
        res["donors"].append(dn)
        res["batches"].append(o)
        res["checks"].append(chk)
        print("pers q", qi, "sec", round(time.time() - t0), flush=True)
        R["tasks"]["pers"] = res
        save()
    return res


if a.mode == "par":
    arms = ["full", "zeroSC", "rec", "NSC", "DSC", "rN_SC", "Nrun"]
    if "lang" in a.tasks:
        task_lang(arms, 8, 4, D.LANG_Q["pilot"][:1])
    if "pers" in a.tasks:
        task_pers(arms, 8, D.PERS_Q["pilot"][:1])
elif a.mode == "pilot":
    if "lang" in a.tasks:
        task_lang(ARMS, 48, 20, D.LANG_Q["pilot"])
    if "pers" in a.tasks:
        task_pers(ARMS, 64, D.PERS_Q["pilot"])
else:
    if "lang" in a.tasks:
        task_lang(ARMS_SCORED, 48, a.nlang, D.LANG_Q[a.mode])
    if "pers" in a.tasks:
        kp = json.load(open(a.keep))["pers"]["keep"] if a.keep else None
        task_pers(ARMS_SCORED, 64, D.PERS_Q[a.mode], kp)
R["sec"] = round(time.time() - t0)
save()
print("done sec", R["sec"], flush=True)
