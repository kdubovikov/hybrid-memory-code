"""NLB-81 shard runner.  One job = a list of shards 'model:draw:L:pos' (pos in Psys, Puser1, Pmid, Ptool, CTRL = KEY + NIAH controls) processed in order; resumable by context id.
Exit codes: 0 = all shards complete, 10 = stopped early (USR1 / deadline) with work remaining.  Contexts are processed one at a time: FULL prefill with hidden + gate capture,
then every policy row in one batch (question from b with the exact host KV), greedy 64 new tokens."""
from __future__ import annotations
import argparse, json, math, signal, sys, time, datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import rebuild_prompts as D       # noqa: E402  (frozen)
import conversation_prompts as RD        # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True)
ap.add_argument("--arms", default=None, help="comma list; default = all arms")
ap.add_argument("--out", required=True)
ap.add_argument("--precision", default="fp32")
ap.add_argument("--first", type=int, default=None, help="only the first N contexts of each shard in (j, language) order (killer test)")
ap.add_argument("--items-root", default=str(RD.ROOT / "items_rep3"))      # replication (draw 3): items_rep3
a = ap.parse_args()
import span_selection as _RL
_RL.RAND_SEED = 20261221      # replication (draw 3): registered random-window seed (span_selection.py itself is unchanged)
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))
BASE_ARMS = ["FULL", "ZERO", "TR5", "TRM", "PAGE128", "PAGEM", "ROLE5", "GATE5", "RAND", "ORACLE"]
out_root = Path(a.out)
out_root.mkdir(parents=True, exist_ok=True)
ENG, ITEMS = {}, {}


def engine(mk):
    if mk not in ENG:
        ENG.clear()
        torch.cuda.empty_cache()
        from span_selection import RPEngine
        ENG[mk] = RPEngine(D.MODELS[mk], a.precision)
        print("loaded", D.MODELS[mk], a.precision, "free GB", round(torch.cuda.mem_get_info()[0] / 1e9), flush=True)
    return ENG[mk]


def items(mk):
    if mk not in ITEMS:
        root = Path(a.items_root) / mk
        ITEMS[mk] = (json.load(open(root / "items.json")), {d: np.load(root / f"tokens_d{d}.npz") for d in (3,)})
    return ITEMS[mk]


def follow(c, txt, hit):
    if c["instr"] == "LANG":
        return D.lang_is(txt, c["lang"])
    return D.key_ok(txt, c["code"])


def run_context(E, c, ids, arms, with_groups):
    from span_selection import policies
    t0 = time.time()
    P = E.prefill_rp(ids[:c["b"]], gates=True)
    torch.cuda.synchronize()
    tm = dict(prefill=time.time() - t0)
    t1 = time.time()
    spec, info = policies(E, P, c, with_groups=with_groups)
    torch.cuda.synchronize()
    tm["select"] = time.time() - t1
    q_ids = ids[c["b"]:]
    states, rt = {}, {}
    for arm in arms:
        s = spec[arm]
        t2 = time.time()
        if s is None:
            states[arm] = None
        elif isinstance(s, str):
            states[arm] = E.zero_states(P)
        else:
            states[arm] = E.replay_pg(P, s)
        torch.cuda.synchronize()
        rt[arm] = round(time.time() - t2, 3)
    names = list(states)
    tg = time.time()
    chunk = E.row_chunk(P["b"], len(names))
    res = {}
    for s0 in range(0, len(names), chunk):
        part = names[s0:s0 + chunk]
        outs, _ = E.generate(P, q_ids, [states[n] for n in part], D.MAXNEW["LANG"])
        for n, (txt, hit, nt) in zip(part, outs):
            r = dict(text=txt, hit_eos=hit, ntok=nt, follow=follow(c, txt, hit))
            if c["instr"] == "LANG":
                r["labels"] = D.lang_labels(txt)
            res[n] = r
    torch.cuda.synchronize()
    tm["gen"] = time.time() - tg
    tm["chunk"] = chunk
    P["cache"] = None
    return res, info, tm, rt


def process_shard(mk, draw, L, pos):
    tag = f"{mk}_d{draw}_L{L}_{pos}"
    outf = out_root / f"{tag}.jsonl"
    meta, arr = items(mk)
    want = (lambda c: c["instr"] in ("KEY", "NIAH")) if pos == "CTRL" else (lambda c: c["instr"] == "LANG" and c["pos"] == pos)
    ctxs = [c for c in meta["contexts"] if c["draw"] == draw and c["L"] == L and want(c)]
    ctxs.sort(key=lambda c: (c["j"], D.LANGS.index(c["lang"]) if c["lang"] else 0, c["instr"]))
    if a.first:
        ctxs = ctxs[:a.first]
    done = {}
    if outf.exists():
        for line in open(outf):
            r = json.loads(line)
            done[r["cid"]] = r
    E = engine(mk)
    f = open(outf, "a")
    t0 = time.time()
    for c in ctxs:
        if STOP["flag"]:
            return False
        if c["cid"] in done:
            continue
        with_groups = (mk == "q4b" and L == 8000 and pos == "Psys" and c["instr"] == "LANG")
        arms = a.arms.split(",") if a.arms else BASE_ARMS + (["G%d" % i for i in range(1, len(E.groups) + 1)] if with_groups else [])
        ids = arr[draw][f"ids|{c['cid']}"].tolist()
        res, info, tm, rt = run_context(E, c, ids, arms, with_groups)
        row = dict(cid=c["cid"], model=mk, draw=draw, L=L, pos=c["pos"], instr=c["instr"], lang=c["lang"], j=c["j"], b=c["b"], code=c["code"], arms=res, info=info,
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
    mk, draw, L, pos = s.split(":")
    if datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("past the deadline: no new shard", flush=True)
        break
    if not process_shard(mk, int(draw), int(L), pos):
        rc = 10
        break
print("exit", rc, flush=True)
sys.exit(rc)
