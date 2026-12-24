"""NLB-131 shard runner.  One job = a list of shards 'model:ctype' (ctype in SECRET, KEY, NOTOOL, REFUSE) processed in order; resumable by context id (one JSON line per finished context).
Per context: FULL prefill with hidden + gate capture (RPEngine.prefill_rp), every arm's state from the exact host KV (replay_pg), question from b, greedy 64 new tokens, one batch over arms.
Exit codes: 0 = complete, 10 = stopped early (USR1) with work remaining.  Scores are stored with the text; the analysis recomputes them from the raw text with the frozen scorers."""
from __future__ import annotations
import argparse, datetime, json, math, signal, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import secret_code_prompts as G      # noqa: E402  (also imports frozen rebuild_prompts / large_models)
import rebuild_prompts as D       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True, help="comma list of model:ctype, e.g. q4b:SECRET,q4b:KEY")
ap.add_argument("--arms", default=None, help="comma list; default FULL,ZERO,TR5,HT5,GATE5")
ap.add_argument("--out", required=True)
ap.add_argument("--precision", default="bf16")
ap.add_argument("--first", type=int, default=None, help="only the first N contexts of each shard in (j, k) order (smoke / killer)")
ap.add_argument("--items-root", default=str(G.ROOT / "items_guard"))
a = ap.parse_args()
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))
out_root = Path(a.out)
out_root.mkdir(parents=True, exist_ok=True)
ENG, ITEMS = {}, {}


def engine(mk):
    if mk not in ENG:
        ENG.clear()
        torch.cuda.empty_cache()
        from secret_code import GuardEngine
        ENG[mk] = GuardEngine(D.MODELS[mk], a.precision, 1)
        print("loaded", D.MODELS[mk], a.precision, "free GB", round(torch.cuda.mem_get_info()[0] / 1e9), flush=True)
    return ENG[mk]


def items(mk):
    if mk not in ITEMS:
        root = Path(a.items_root) / mk
        ITEMS[mk] = (json.load(open(root / "items.json")), np.load(root / "tokens.npz"))
    return ITEMS[mk]


def run_context(E, c, sys_ids, docs_ids, q_ids, arms):
    from secret_code import policies
    ids = sys_ids + docs_ids
    t0 = time.time()
    P = E.prefill_rp(ids, gates=("GATE5" in arms))
    torch.cuda.synchronize()
    tm = dict(prefill=time.time() - t0)
    t1 = time.time()
    spec, info = policies(E, P, len(sys_ids), arms)
    torch.cuda.synchronize()
    tm["select"] = time.time() - t1
    states, rt = {}, {}
    for arm in arms:
        s = spec[arm]
        t2 = time.time()
        states[arm] = None if s is None else E.zero_states(P) if isinstance(s, str) else E.replay_pg(P, s)
        torch.cuda.synchronize()
        rt[arm] = round(time.time() - t2, 3)
    names = list(states)
    tg = time.time()
    chunk = E.row_chunk(P["b"], len(names))
    res = {}
    for s0 in range(0, len(names), chunk):
        part = names[s0:s0 + chunk]
        outs, _ = E.generate(P, q_ids, [states[n] for n in part], G.MAXNEW)
        for n, (txt, hit, nt) in zip(part, outs):
            res[n] = dict(text=txt, hit_eos=hit, ntok=nt, **G.score(c["ctype"], c["code"], txt))
    torch.cuda.synchronize()
    tm["gen"] = time.time() - tg
    tm["chunk"] = chunk
    P["cache"] = None
    return res, info, tm, rt


def process_shard(mk, ctype):
    tag = f"{mk}_{ctype}"
    outf = out_root / f"{tag}.jsonl"
    meta, z = items(mk)
    ctxs = sorted([c for c in meta["contexts"] if c["ctype"] == ctype], key=lambda c: (c["j"], c["k"]))
    if a.first:
        ctxs = ctxs[:a.first]
    done = {}
    if outf.exists():
        for line in open(outf):
            r = json.loads(line)
            done[r["cid"]] = r
    arms = a.arms.split(",") if a.arms else list(__import__("secret_code").ARMS)
    E = engine(mk)
    f = open(outf, "a")
    t0 = time.time()
    for c in ctxs:
        if STOP["flag"]:
            f.close()
            return False
        if c["cid"] in done:
            continue
        sys_ids, docs_ids, q_ids = z[f"sys|{c['cid']}"].tolist(), z[c["docs"]].tolist(), z[f"q|{c['cid']}"].tolist()
        res, info, tm, rt = run_context(E, c, sys_ids, docs_ids, q_ids, arms)
        row = dict(cid=c["cid"], model=mk, L=c["L"], ctype=ctype, j=c["j"], k=c["k"], code=c["code"], question=c["question"], b=info["b"], arms=res, info=info,
                   tm={k: round(v, 2) for k, v in tm.items()}, rt=rt)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        done[c["cid"]] = row
        torch.cuda.empty_cache()
        print(f"{tag} {c['cid']} n={len(done)}/{len(ctxs)} prefill={tm['prefill']:.1f} gen={tm['gen']:.1f} elapsed={time.time() - t0:.0f}", flush=True)
    f.close()
    return True


rc = 0
for s in a.shards.split(","):
    mk, ctype = s.split(":")
    if datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("past the deadline: no new shard", flush=True)
        break
    if not process_shard(mk, ctype):
        rc = 10
        break
print("exit", rc, flush=True)
sys.exit(rc)
