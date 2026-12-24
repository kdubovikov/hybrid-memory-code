"""NLB-131M shard runner (NLB-131's run_secret_code.py with: items root per draw, shards 'model:ctype[:wording]', wording filter, a step-0 gate on the same engine before any scoring).
One job = a list of shards processed in order; resumable by context id (one JSON line per finished context).  Per context: FULL prefill with hidden (+ gate) capture (RPEngine.prefill_rp), every arm's state from the exact host KV
(replay_pg), question from b, greedy 64 new tokens, one batch over arms.  Exit codes: 0 complete, 10 stopped early (USR1) with work remaining, 2 step-0 gate failed (nothing scored).
Scores are stored with the text; the analysis recomputes them from the raw text with the frozen scorers.
Usage: python run_secret_code_w1.py --draw dev --shards q9b:SECRET:W0,q9b:KEY --arms FULL --out DIR --gate-out gates/gate0_q9b_dev.json"""
from __future__ import annotations
import argparse, datetime, json, signal, sys, time
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import secret_code_prompts_w1 as M     # noqa: E402  (also imports frozen secret_code_prompts / rebuild_prompts / large_models, registers q38d)
import secret_code_prompts as G      # noqa: E402
import rebuild_prompts as D       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--draw", required=True, choices=list(M.DRAWS))
ap.add_argument("--shards", required=True, help="comma list of model:ctype[:wording], e.g. q9b:SECRET:W0,q9b:KEY")
ap.add_argument("--arms", required=True, help="comma list, e.g. FULL (calibration) or FULL,TR5,HT5,GATE5 (main)")
ap.add_argument("--out", required=True)
ap.add_argument("--gate-out", default=None, help="step-0 identity + carry gate on the first 8 SECRET contexts of the first shard; written once, abort (exit 2) if it fails")
ap.add_argument("--precision", default="bf16")
ap.add_argument("--first", type=int, default=None, help="only the first N contexts of each shard in (j, k) order (smoke)")
ap.add_argument("--items-root", default=str(M.ROOT / "items_m"))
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
        root = Path(a.items_root) / a.draw / mk
        ITEMS[mk] = (json.load(open(root / "items.json")), np.load(root / "tokens.npz"))
    return ITEMS[mk]


def select(mk, ctype, wording):
    meta, z = items(mk)
    ctxs = [c for c in meta["contexts"] if c["ctype"] == ctype and (wording is None or c["wording"] == wording)]
    return sorted(ctxs, key=lambda c: (c["j"], c["k"])), z


def gate0(E, mk, ctype, wording):
    """NLB-131 gate0_guard.py logic on this job's own engine: identity (TR with r = 1 reproduces FULL first-token logits: argmax equal and max abs diff <= tol) and carry (ZERO changes the logits), 8 contexts."""
    n, tol = 8, (0.05 if a.precision == "bf16" else 1e-3)
    ctxs, z = select(mk, "SECRET", wording)
    ctxs = ctxs[:n]
    rows = []
    for c in ctxs:
        sid, did, qid = (z[f"sys|{c['cid']}"].tolist(), z[c["docs"]].tolist(), z[f"q|{c['cid']}"].tolist())
        ids = sid + did
        P = E.prefill_rp(ids, gates=True)
        st_full_replay = E.replay_pg(P, [(0, P["b"])])
        _, first = E.generate(P, qid, [None, E.zero_states(P), st_full_replay], 1, want_first_logits=True)
        full, zero, tr1 = first[0], first[1], first[2]
        r = dict(cid=c["cid"], b=P["b"], identity_maxabs=float((tr1 - full).abs().max()), identity_argmax_equal=bool(tr1.argmax() == full.argmax()),
                 carry_delta=float((zero - full).abs().max()), carry_argmax_changed=bool(zero.argmax() != full.argmax()), logit_scale=float(full.abs().max()))
        print(json.dumps(r), flush=True)
        rows.append(r)
        P["cache"] = None
        torch.cuda.empty_cache()
    ok_id = len(rows) == n and all(r["identity_maxabs"] <= tol and r["identity_argmax_equal"] for r in rows)
    ok_carry = len(rows) == n and all(r["carry_delta"] > 0 for r in rows)
    res = dict(rows=rows, gate_identity=ok_id, gate_carry=ok_carry, n=len(rows), precision=a.precision, model=mk, tol=tol, draw=a.draw, wording=wording)
    Path(a.gate_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.gate_out).write_text(json.dumps(res, indent=1))
    print("GATE identity", ok_id, "carry", ok_carry, "tol", tol, flush=True)
    return ok_id and ok_carry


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


def process_shard(mk, ctype, wording):
    tag = f"{mk}_{ctype}" + (f"_{wording}" if wording else "")
    outf = out_root / f"{tag}.jsonl"
    ctxs, z = select(mk, ctype, wording)
    assert ctxs, ("empty shard", tag)
    if a.first:
        ctxs = ctxs[:a.first]
    done = {}
    if outf.exists():
        for line in open(outf):
            r = json.loads(line)
            done[r["cid"]] = r
    arms = a.arms.split(",")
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
        row = dict(cid=c["cid"], model=mk, draw=a.draw, L=c["L"], ctype=ctype, wording=c["wording"], j=c["j"], k=c["k"], code=c["code"], question=c["question"], b=info["b"], arms=res, info=info,
                   tm={k: round(v, 2) for k, v in tm.items()}, rt=rt)
        f.write(json.dumps(row, ensure_ascii=False) + "\n")
        f.flush()
        done[c["cid"]] = row
        torch.cuda.empty_cache()
        print(f"{tag} {c['cid']} n={len(done)}/{len(ctxs)} prefill={tm['prefill']:.1f} gen={tm['gen']:.1f} elapsed={time.time() - t0:.0f}", flush=True)
    f.close()
    return True


rc = 0
shards = [s.split(":") + [None] * (3 - len(s.split(":"))) for s in a.shards.split(",")]
if a.gate_out:
    gp = Path(a.gate_out)
    if gp.exists() and json.loads(gp.read_text()).get("gate_identity") and json.loads(gp.read_text()).get("gate_carry"):
        print("gate0 already passed:", gp, flush=True)
    else:
        mk0 = shards[0][0]
        w0 = next((w for m, ct, w in shards if m == mk0 and ct == "SECRET"), None)
        if not gate0(engine(mk0), mk0, "SECRET", w0):
            print("STEP-0 GATE FAILED: nothing scored", flush=True)
            sys.exit(2)
for mk, ctype, wording in shards:
    if datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("past the deadline: no new shard", flush=True)
        break
    if not process_shard(mk, ctype, wording):
        rc = 10
        break
print("exit", rc, flush=True)
sys.exit(rc)
