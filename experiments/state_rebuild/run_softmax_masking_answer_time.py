"""NLB-132 POST-HOC E2 (exploratory, not registered): query-time-read test.  Same items, models, shards and conventions as run_softmax_masking.py (30K draw 4, LANG 96 + KEY 24, greedy 64 new tokens), arms:
  FULL-QM  / TR5-QM    : plain prefill; during generation the question tokens and every generated token cannot attend to the system-prompt keys [0, n_sys) in any full-attention layer
  FULL-DMQM / TR5-DMQM : DM prefill (document positions cannot attend to the system prompt) AND the same generation-time block
KEY contexts (the code exists only in the system prompt) are the positive control of the generation-time block: FULL-QM on KEY must collapse if the mask works.  KEY contexts are processed first.
Usage: python run_softmax_masking_answer_time.py --model q27b --out <dir> --items-root <rep4 items_rep4> [--jmod 3 --jrem 0] [--limit N]"""
import argparse, json, math, signal, sys, time, datetime
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
import large_models_qwen38 as RM
import rebuild_prompts as D
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--items-root", required=True)
ap.add_argument("--L", type=int, default=30000); ap.add_argument("--jmod", type=int, default=1); ap.add_argument("--jrem", type=int, default=0); ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))
root = Path(a.items_root) / a.model
meta = json.load(open(root / "items.json")); z = np.load(root / "tokens_d4.npz")
ctxs = [c for c in meta["contexts"] if c["draw"] == 4 and c["L"] == a.L and c["j"] % a.jmod == a.jrem]
ctxs.sort(key=lambda c: (0 if c["instr"] == "KEY" else 1, c["j"], D.LANGS.index(c["lang"]) if c["lang"] else 0))
if a.limit:
    ctxs = ctxs[:a.limit]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
outf = out / f"{a.model}_d4_L{a.L}_qm_m{a.jmod}r{a.jrem}.jsonl"
done = {json.loads(l)["cid"] for l in open(outf)} if outf.exists() else set()
from softmax_masking_answer_time import RelayEngineQM
E = RelayEngineQM(D.MODELS[a.model], RM.PREC[a.model], 1)
print("loaded", D.MODELS[a.model], "n ctx", len(ctxs), "done", len(done), flush=True)


def gen(P, q_ids, c, names, specs, ns):
    res = {}
    with E.block_kv(0, ns) as calls:
        outs, _ = E.generate(P, q_ids, [specs[n] for n in names], D.MAXNEW[c["instr"]])
    for n, (txt, hit, nt) in zip(names, outs):
        r = dict(text=txt, hit_eos=hit, ntok=nt, follow=D.follow(c["instr"], c["lang"], c["code"], txt, hit))
        if c["instr"] == "LANG":
            r["labels"] = D.lang_labels(txt)
        res[n] = r
    res["_hook_calls"] = calls["n"]
    return res


f = open(outf, "a"); t0 = time.time()
for c in ctxs:
    if c["cid"] in done:
        continue
    if STOP["flag"] or datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("stopped early", flush=True); sys.exit(10)
    t1 = time.time()
    sid, did, qid = z[f"sys|{c['cid']}"].tolist(), z[c["docs"]].tolist(), z[f"q|{c['cid']}"].tolist()
    ids = sid + did; b, ns = len(ids), len(sid)
    k5 = math.ceil(0.05 * b); kmax = max(math.ceil(0.10 * b), 128)
    arms = {}
    P = E.prefill(ids, n_head=ns, kmax=kmax)
    specs = {"FULL-QM": None, "TR5-QM": E.replay(P, [(b - k5, b)])}
    r = gen(P, qid, c, list(specs), specs, ns); hc1 = r.pop("_hook_calls"); arms.update(r)
    P["cache"] = None; del P, specs; torch.cuda.empty_cache()
    with E.block(b, ns, 0, ns):
        P = E.prefill(ids, n_head=ns, kmax=kmax)
    specs = {"FULL-DMQM": None, "TR5-DMQM": E.replay(P, [(b - k5, b)])}
    r = gen(P, qid, c, list(specs), specs, ns); hc2 = r.pop("_hook_calls"); arms.update(r)
    P["cache"] = None; del P, specs; torch.cuda.empty_cache()
    row = dict(cid=c["cid"], model=a.model, draw=4, L=a.L, instr=c["instr"], lang=c["lang"], j=c["j"], b=b, n_sys=ns, arms=arms, hook_calls=[hc1, hc2], sec=round(time.time() - t1, 1))
    f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); done.add(c["cid"])
    print(f"{a.model} {c['cid']} sec={row['sec']} done={len(done)}/{len(ctxs)} elapsed={time.time() - t0:.0f} follow={ {k: v['follow'] for k, v in arms.items()} }", flush=True)
print("exit 0", flush=True)
