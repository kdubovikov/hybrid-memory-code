"""[NLB-132R port of run_softmax_masking.py: d4 -> d5 only]  NLB-132 step B (causal): the document-to-instruction attention mask in the two dense 27B models (q27b = Qwen3.5-27B, q36d = Qwen3.6-27B), 30K, draw 4 (frozen NLB-80R token tables), LANG (96) and KEY (24) contexts.
Per context three FULL prefills, each followed by one generation batch (greedy, 64 new tokens, the frozen Engine.generate):
  plain  : arms FULL, TR5                           (NLB-80 definitions: TR5 = replay of the last ceil(0.05 b) positions' group-input hiddens through the linear layers)
  DM     : arms FULL-DM, TR5-DM                     (prefill in which, in every full-attention layer, queries at document positions [n_sys, b) cannot attend to the system-prompt positions [0, n_sys); TR5-DM = TR5 over that prefill's hiddens;
                                                      question and generated tokens attend normally)
  RM     : arms FULL-RM, TR5-RM                     (control: the same mask over a random 26-token (= n_sys) document span whose start is uniform in [n_sys, n_sys + 1000) (about the same distance from the tail), seed [20261224, j]:
                                                      queries at positions >= the span end cannot attend to the span)
Resumable by context id (one JSON line per finished context); sharded by j (--jmod K --jrem r).  Exit 10 on USR1 / deadline with work remaining.
Usage: python run_softmax_masking.py --model q27b --out <dir> --items-root <rep4 items_rep4> [--jmod 3 --jrem 0] [--limit N]"""
import argparse, json, math, signal, sys, time, datetime
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
import large_models_qwen38 as RM
import rebuild_prompts as D
ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--out", required=True); ap.add_argument("--items-root", required=True)
ap.add_argument("--L", type=int, default=30000); ap.add_argument("--jmod", type=int, default=1); ap.add_argument("--jrem", type=int, default=0)
ap.add_argument("--limit", type=int, default=None); ap.add_argument("--arms-set", default="all", help="all | plain | dm | rm (smoke)")
a = ap.parse_args()
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))
RM_SEED = 20261224
RM_SPAN, RM_RANGE = 26, 1000
root = Path(a.items_root) / a.model
meta = json.load(open(root / "items.json")); z = np.load(root / "tokens_d5.npz")
ctxs = [c for c in meta["contexts"] if c["draw"] == 5 and c["L"] == a.L and c["j"] % a.jmod == a.jrem]
ctxs.sort(key=lambda c: (0 if c["instr"] == "LANG" else 1, c["j"], D.LANGS.index(c["lang"]) if c["lang"] else 0))
if a.limit:
    ctxs = ctxs[:a.limit]
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
outf = out / f"{a.model}_d5_L{a.L}_mask_m{a.jmod}r{a.jrem}.jsonl"
done = set()
if outf.exists():
    done = {json.loads(l)["cid"] for l in open(outf)}
from softmax_masking import RelayEngine
E = RelayEngine(D.MODELS[a.model], RM.PREC[a.model], 1)
print("loaded", D.MODELS[a.model], RM.PREC[a.model], "free GB", round(torch.cuda.mem_get_info()[0] / 1e9), "n ctx", len(ctxs), "done", len(done), flush=True)


def gen_arms(P, q_ids, c, names, specs):
    chunk = E.row_chunk(P["b"], len(names))
    res = {}
    for s in range(0, len(names), chunk):
        part = names[s:s + chunk]
        outs, _ = E.generate(P, q_ids, [specs[n] for n in part], D.MAXNEW[c["instr"]])
        for n, (txt, hit, nt) in zip(part, outs):
            r = dict(text=txt, hit_eos=hit, ntok=nt, follow=D.follow(c["instr"], c["lang"], c["code"], txt, hit))
            if c["instr"] == "LANG":
                r["labels"] = D.lang_labels(txt)
            res[n] = r
    return res


f = open(outf, "a")
t0 = time.time()
for c in ctxs:
    if c["cid"] in done:
        continue
    if STOP["flag"] or datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("stopped early", flush=True); sys.exit(10)
    t1 = time.time()
    sid, did, qid = z[f"sys|{c['cid']}"].tolist(), z[c["docs"]].tolist(), z[f"q|{c['cid']}"].tolist()
    ids = sid + did
    b, ns = len(ids), len(sid)
    k5 = math.ceil(0.05 * b)
    kmax = max(math.ceil(0.10 * b), 128)
    arms, tm = {}, {}
    plan = [("plain", "", None), ("dm", "-DM", (ns, 0, ns))]
    s0 = int(np.random.default_rng([RM_SEED, c["j"]]).integers(ns, ns + RM_RANGE))
    plan.append(("rm", "-RM", (s0 + RM_SPAN, s0, s0 + RM_SPAN)))
    for kind, suf, blk in plan:
        if a.arms_set not in ("all", kind):
            continue
        tp = time.time()
        if blk is None:
            P = E.prefill(ids, n_head=ns, kmax=kmax)
        else:
            with E.block(b, *blk) as calls:
                P = E.prefill(ids, n_head=ns, kmax=kmax)
            assert calls["n"] == len(E.full), calls
        torch.cuda.synchronize(); tm[kind + "_prefill"] = round(time.time() - tp, 1)
        specs = {"FULL" + suf: None, "TR5" + suf: E.replay(P, [(b - k5, b)])}
        tg = time.time()
        arms.update(gen_arms(P, qid, c, list(specs), specs))
        torch.cuda.synchronize(); tm[kind + "_gen"] = round(time.time() - tg, 1)
        P["cache"] = None; del P, specs
        torch.cuda.empty_cache()
    row = dict(cid=c["cid"], model=a.model, draw=5, L=a.L, instr=c["instr"], lang=c["lang"], j=c["j"], b=b, n_sys=ns, rm_span=[s0, s0 + RM_SPAN], arms=arms, sec=round(time.time() - t1, 1), tm=tm)
    f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush(); done.add(c["cid"])
    print(f"{a.model} {c['cid']} sec={row['sec']} tm={tm} done={len(done)}/{len(ctxs)} elapsed={time.time() - t0:.0f}", flush=True)
print("exit 0", flush=True)
