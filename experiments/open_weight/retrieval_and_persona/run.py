"""Stage 2 (wave 45): (a) persona with a design that can pass the gate (strong persona descriptions, per-model keep set from a pilot of 15 personas x 12 questions, 12 neutral topic questions per
draw in ONE batch per arm, arms of H2H plus zeroS / zeroC), (b) the copy pole under real-state replacement (dictionary retrieval, exact match).  Registration: [record s2_main, not released].  Cluster only.
Plumbing copied from experiments/open_weight/generation_patching/run.py (left-padded prefill, edits of S / conv window of the 24 linear layers at the end of the context, rec-only = every context column masked with positions restarted at 0).
Tasks: pilotp (persona keep-set pilot), pers2 (scored persona draws d1 / d2), copy (scored retrieval draws d1 / d2), par (identity checks on both tasks with a few rows)."""
import argparse, copy, json, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
from hybridmem import hybrid_cache as L
from experiments.open_weight.retrieval_and_persona import prompts as D
Z = L.Z

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--task", required=True, choices=["pilotp", "pers2", "copy", "par", "parc", "scored"])
ap.add_argument("--draw", default="d1", choices=["d1", "d2"])
ap.add_argument("--keep", default=None, help="keep_s2_<tag>.json from the persona pilot analysis")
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
R = {"task": a.task, "draw": a.draw, "model": a.model, "family": FAM, "open": OPEN, "close": CLOSE}
SEEDB = {"pilotp": 45200, "par": 45201, "pilot": 45202, "d1": 45210, "d2": 45220}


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
    """q: one string (shared by all rows) or a list of B strings (per-row; equal token length asserted)."""
    if isinstance(q, str):
        ids = tok(q + CLOSE, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)
        return ids.expand(B, -1)
    xs = [tok(x + CLOSE, add_special_tokens=False).input_ids for x in q]
    assert len({len(x) for x in xs}) == 1, sorted({len(x) for x in xs})
    return torch.tensor(xs, device=dev)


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




MAXR = 48
ARMS_PERS = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "PSC", "rN_SC"]
ARMS_COPY = ["full", "Nrun", "zeroSC", "zeroS", "zeroC", "rec", "NSC", "NS", "NC", "DSC", "DS", "DC", "rN_SC", "rN_SC03", "rN_SC01"]


def task_persona(split, arms, ncont, keep=None):
    """all rows of the kept personas x the split's 12 neutral questions in ONE batch (per-row query; the question template has equal token length for every topic)."""
    names = [p for p in D.PNAMES if keep is None or p in keep]
    n = len(names)
    qs = D.PERS_TOPICS[split]
    rows, meta = [], []
    for j, w in enumerate(qs):
        for i, p in enumerate(names):
            dn = names[(i + 1 + (j % 6)) % n] if keep is not None else D.PNAMES[(D.PNAMES.index(p) + 1 + (j % 6)) % 15]
            r = D.pers_texts(p, dn)
            r["q"] = D.topic_q(w)
            rows.append(r)
            meta.append(dict(host=p, donor=dn, topic=w, item=i, qi=j))
    sd = SEEDB["d1" if split == "d1" else "d2" if split == "d2" else "pilotp"]
    o, chk = {}, {}
    for ci in range(0, len(rows), MAXR):                       # chunks keep the four prefilled caches inside the GPU memory (9B / Olmo OOM at 180 rows; Addendum A2)
        rr = rows[ci:ci + MAXR]
        texts = {k: [r[k] for r in rr] for k in ("tH", "tD", "tN", "tP")}
        oc, cc = do_batch(texts, [r["q"] for r in rr], ncont, arms, sd + 13 * (ci // MAXR))
        for arm, tx in oc.items():
            o.setdefault(arm, []).extend(tx)
        for k, v in cc.items():
            chk.setdefault(k, []).extend(v)
        print("persona chunk", ci // MAXR, "sec", round(time.time() - t0), flush=True)
    R.update(names=names, meta=meta, batch=o, checks=chk, split=split)
    save()


def task_copy(split, arms, nitems=48, ncont=16):
    keys_ok = D.keys_ok(tok, CLOSE)
    items = D.copy_items(split, nitems, keys_ok)
    texts = {k: [x[k] for x in items] for k in ("tH", "tD", "tN", "tP")}
    o, chk = do_batch(texts, [x["q"] for x in items], ncont, arms, SEEDB[split])
    R.update(items=[dict(key=x["key"], vH=x["vH"], vD=x["vD"]) for x in items], batch=o, checks=chk, split=split, nkeys=len(keys_ok))
    save()


if a.task == "par":
    task_persona("pilot", ["full", "Nrun", "zeroSC", "rec", "NSC", "DSC", "rN_SC"], 24, keep=["pirate", "robot", "cosmonaut", "knight"])
    R2 = dict(R); json.dump(R2, open(str(out_path) + ".pers", "w"), ensure_ascii=False)
    task_copy("pilot", ["full", "Nrun", "zeroSC", "rec", "NSC", "DSC", "rN_SC"], nitems=8)
elif a.task == "parc":
    task_copy("pilot", ["full", "Nrun", "zeroSC", "rec", "NSC", "DSC", "rN_SC"], nitems=8)
elif a.task == "pilotp":
    task_persona("pilot", ["full", "Nrun"], 64)
elif a.task == "scored":
    # Addendum A4: one job per model (the 90 s load is paid once): persona d1, d2 then copy d1, d2; files <out stem>_pers_d1.json etc.
    kp = json.load(open(a.keep))["keep"]
    base = {k: R[k] for k in ("task", "model", "family", "open", "close")}
    for d in ("d1", "d2"):
        R.clear(); R.update(base); R["draw"] = d
        task_persona(d, ARMS_PERS, 64, keep=kp)
        Path(str(out_path).replace(".json", f"_pers_{d}.json")).write_text(json.dumps(R, ensure_ascii=False))
        print("persona", d, "done sec", round(time.time() - t0), flush=True)
    for d in ("d1", "d2"):
        R.clear(); R.update(base); R["draw"] = d
        task_copy(d, ARMS_COPY)
        Path(str(out_path).replace(".json", f"_copy_{d}.json")).write_text(json.dumps(R, ensure_ascii=False))
        print("copy", d, "done sec", round(time.time() - t0), flush=True)
elif a.task == "pers2":
    kp = json.load(open(a.keep))["keep"]
    task_persona(a.draw, ARMS_PERS, 64, keep=kp)
elif a.task == "copy":
    task_copy(a.draw, ARMS_COPY)
R["sec"] = round(time.time() - t0)
save()
print("done", R["sec"], flush=True)
