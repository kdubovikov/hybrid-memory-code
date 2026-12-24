"""NLB-133 shard runner.  Shards 'KIND:model:tag':  L8:q4b:Puser1 | L8:q4b:Pmid | L8:q4b:CTRL | L8:q9b:Pmid | L8:q9b:CTRL   (8K multi-turn, fp32)
                                                  S30:q9b:ALL | S30:q35m:ALL                                          (30K single-instruction layout, bf16)
                                                  R:q9b:vt16000 | R:q9b:vt32000 | R:q9b:mk216000 | R:q9b:mk232000       (RULER, bf16)
Resumable by context id.  Exit codes: 0 = all shards complete, 10 = stopped early (USR1 / deadline) with work remaining.  One context at a time: FULL prefill with hidden, gate and SNAP-vote
capture, then every policy row in batches (question segment from b with the exact host KV), greedy decoding."""
from __future__ import annotations
import argparse, json, signal, sys, time, datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import large_models as SM       # noqa: E402,F401  (frozen NLB-80: adds model keys q27b / q35m to D.MODELS)
import rebuild_prompts as D           # noqa: E402  (frozen)
import gate_spans_prompts as GD            # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--arms", default=None, help="comma list of arm names; default = all")
ap.add_argument("--first", type=int, default=None, help="only the first N contexts of each shard (smoke / killer)")
ap.add_argument("--items-root", default=str(GD.OUT))
ap.add_argument("--no-snap", action="store_true")
a = ap.parse_args()
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))
out_root = Path(a.out)
out_root.mkdir(parents=True, exist_ok=True)
ENG, ITEMS = {}, {}


def engine(mk, precision):
    key = (mk, precision)
    if key not in ENG:
        ENG.clear()
        torch.cuda.empty_cache()
        if precision == "fp32":
            from gate_spans import GFEngine
            ENG[key] = GFEngine(D.MODELS[mk], "fp32")
        else:
            from gate_spans import make_scale_engine
            ENG[key] = make_scale_engine()(D.MODELS[mk], precision)
        print("loaded", D.MODELS[mk], precision, "free GB", round(torch.cuda.mem_get_info()[0] / 1e9), flush=True)
    return ENG[key]


def items(name):
    if name not in ITEMS:
        root = Path(a.items_root) / name
        ITEMS[name] = (json.load(open(root / "items.json")), np.load(root / "tokens.npz"))
    return ITEMS[name]


def ruler_score(txt, outs):
    """RULER's string_match_all for one item (scripts/eval/synthetic/constants.py, copied): share of reference strings contained (case-insensitive) in the prediction"""
    return sum(1.0 if r.lower() in txt.lower() else 0.0 for r in outs) / len(outs)


def follow(c, txt):
    if c["cell"] == "R":
        return ruler_score(txt, c["outputs"])
    if c["instr"] == "LANG":
        return D.lang_is(txt, c["lang"])
    return D.key_ok(txt, c["code"])


def run_context(E, c, ids, arms_sel):
    from gate_spans import policies_gf
    t0 = time.time()
    P = E.prefill_gf(ids[:c["b"]], snap=not a.no_snap)
    torch.cuda.synchronize()
    tm = dict(prefill=time.time() - t0)
    t1 = time.time()
    spec, info = policies_gf(E, P, c, c["cell"])
    torch.cuda.synchronize()
    tm["select"] = time.time() - t1
    arms = [x for x in spec if (arms_sel is None or x in arms_sel)]
    q_ids = ids[c["b"]:]
    states, rt = {}, {}
    for arm in arms:
        s = spec[arm]
        t2 = time.time()
        states[arm] = None if s is None else E.replay_pg(P, s)
        torch.cuda.synchronize()
        rt[arm] = round(time.time() - t2, 3)
    names = list(states)
    tg = time.time()
    chunk = E.row_chunk(P["b"], len(names))
    max_new = c.get("max_new") or D.MAXNEW["LANG"]
    res = {}
    for s0 in range(0, len(names), chunk):
        part = names[s0:s0 + chunk]
        outs, _ = E.generate(P, q_ids, [states[n] for n in part], max_new)
        for n, (txt, hit, nt) in zip(part, outs):
            r = dict(text=txt, hit_eos=hit, ntok=nt, follow=follow(c, txt))
            if c["instr"] == "LANG":
                r["labels"] = D.lang_labels(txt)
            res[n] = r
    torch.cuda.synchronize()
    tm["gen"] = time.time() - tg
    tm["chunk"] = chunk
    P["cache"] = None
    return res, info, tm, rt


def parse(s):
    kind, mk, tag = s.split(":")
    if kind == "L8":
        name, prec = f"l8_{mk}", "fp32"
        want = (lambda c: c["instr"] in ("KEY", "NIAH")) if tag == "CTRL" else (lambda c: c["instr"] == "LANG" and c["pos"] == tag)
    elif kind == "S30":
        name, prec = f"s30_{mk}", "bf16"
        want = lambda c: True
    else:
        name, prec = f"ruler_{tag}", "bf16"
        want = lambda c: True
    return kind, mk, tag, name, prec, want


def process_shard(s):
    kind, mk, tag, name, prec, want = parse(s)
    outf = out_root / (s.replace(":", "_") + ".jsonl")
    meta, arr = items(name)
    ctxs = [c for c in meta["contexts"] if want(c)]
    ctxs.sort(key=lambda c: (c["j"], D.LANGS.index(c["lang"]) if c.get("lang") else 0, c["instr"]))
    if a.first:
        ctxs = ctxs[:a.first]
    done = set()
    if outf.exists():
        for line in open(outf):
            done.add(json.loads(line)["cid"])
    E = engine(mk, prec)
    f = open(outf, "a")
    t0 = time.time()
    n = len(done)
    for c in ctxs:
        if STOP["flag"]:
            return False
        if c["cid"] in done:
            continue
        ids = arr[f"ids|{c['cid']}"].tolist()
        res, info, tm, rt = run_context(E, c, ids, a.arms.split(",") if a.arms else None)
        row = dict(cid=c["cid"], kind=kind, model=mk, cell=c["cell"], L=c["L"], pos=c.get("pos"), instr=c["instr"], lang=c.get("lang"), j=c["j"], b=c["b"], code=c.get("code"),
                   outputs=c.get("outputs"), arms=res, info=info, tm={k: round(v, 2) for k, v in tm.items()}, rt=rt)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        n += 1
        torch.cuda.empty_cache()
        print(f"{s} {c['cid']} n={n}/{len(ctxs)} prefill={tm['prefill']:.1f} gen={tm['gen']:.1f} elapsed={time.time() - t0:.0f}", flush=True)
    f.close()
    return True


rc = 0
for s in a.shards.split(","):
    if datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("past the deadline: no new shard", flush=True)
        break
    if not process_shard(s):
        rc = 10
        break
print("exit", rc, flush=True)
sys.exit(rc)
