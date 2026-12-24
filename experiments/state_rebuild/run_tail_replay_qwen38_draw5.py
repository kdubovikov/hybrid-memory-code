"""[NLB-132R port of run_tail_replay_qwen38.py: tokens_d{d} loader restricted to draw 5; nothing else changed]  NLB-132 copy of NLB-80R run_tail_replay_draw4.py (= NLB-80 run_tail_replay_large.py + draw 4): only changes are the model-key import (large_models_qwen38), the deadline and this line.  Original: NLB-80 shard runner (= the rep3 run_tail_replay.py with ScaleEngine, --ngpu and the scale model keys; nothing else changed).  Original docstring: NLB-30 shard runner.  One job = a list of shards 'model:draw:L:instr' processed in order; resumable by context id (one JSON line per finished context).
Exit codes: 0 = all shards complete, 10 = stopped early (USR1 / deadline) with work remaining.
Contract of the screen (registration: testable if FULL follow >= 0.8 on the 16-context screen): after the first 16 contexts of a draw-1 cell (j, language order) the FULL follow is
computed; below 0.8 the cell is written as UNTESTABLE (screen file) and the rest of the cell, and the draw-2 cell, is not run."""
from __future__ import annotations
import argparse, json, math, signal, sys, time, datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import large_models_qwen38  # noqa: E402,F401  (NLB-132: scale models + q36d + q38d keys)
import rebuild_prompts as D       # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True, help="comma list of model:draw:L:instr, e.g. q4b:1:8000:LANG")
ap.add_argument("--arms", default=None, help="comma list; default = all arms of the instruction")
ap.add_argument("--out", required=True, help="results dir")
ap.add_argument("--precision", default="fp32")
ap.add_argument("--ngpu", type=int, default=1)
ap.add_argument("--no-screen", action="store_true")
ap.add_argument("--limit", type=int, default=None, help="smoke: first N contexts of a shard")
ap.add_argument("--items-root", default=str(D.ROOT / "items"))
a = ap.parse_args()
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))

ALL_ARMS = {"LANG": ["FULL", "ZERO", "TR5", "TR10", "K128", "HT5", "DS"], "END": ["FULL", "ZERO", "TR5", "TR10", "K128", "HT5"], "KEY": ["FULL", "ZERO", "TR5", "TR10", "K128", "HT5"]}
DONOR = {"fr": "de", "de": "es", "es": "fr"}      # donor language of the DS arm (same documents, next language in the cycle)
out_root = Path(a.out)
out_root.mkdir(parents=True, exist_ok=True)
ENG = {}
ITEMS = {}
TM = {}


def engine(mk):
    if mk not in ENG:
        ENG.clear()
        torch.cuda.empty_cache()
        from tail_replay_engine_large import ScaleEngine
        ENG[mk] = ScaleEngine(D.MODELS[mk], a.precision, a.ngpu)
        print("loaded", D.MODELS[mk], a.precision, "free GB", round(torch.cuda.mem_get_info()[0] / 1e9), flush=True)
    return ENG[mk]


def items(mk):
    if mk not in ITEMS:
        root = Path(a.items_root) / mk
        meta = json.load(open(root / "items.json"))
        arr = {d: np.load(root / f"tokens_d{d}.npz") for d in (5,) if (root / f"tokens_d{d}.npz").exists()}
        ITEMS[mk] = (meta, arr)
    return ITEMS[mk]


def ctx_arrays(mk, c):
    meta, arr = items(mk)
    z = arr[c["draw"]]
    return z[f"sys|{c['cid']}"].tolist(), z[c["docs"]].tolist(), z[f"q|{c['cid']}"].tolist()


def run_context(E, c, P, donor_states, arms, q_ids):
    """P: prefill dict for the host; returns {arm: result}"""
    b = P["b"]
    k5, k10 = math.ceil(0.05 * b), math.ceil(0.10 * b)
    spec = {}
    tr0 = time.time()
    for arm in arms:
        if arm == "FULL":
            spec[arm] = None
        elif arm == "ZERO":
            spec[arm] = E.zero_states(P)
        elif arm == "TR5":
            spec[arm] = E.replay(P, [(b - k5, b)])
        elif arm == "TR10":
            spec[arm] = E.replay(P, [(b - k10, b)])
        elif arm == "K128":
            spec[arm] = E.replay(P, [(b - 128, b)])
        elif arm == "HT5":
            spec[arm] = E.replay(P, [(0, c["n_sys"]), (b - k5, b)])
        elif arm == "DS":
            spec[arm] = donor_states
    names = list(spec)
    torch.cuda.synchronize()
    TM["replay"] = time.time() - tr0
    tg0 = time.time()
    chunk = E.row_chunk(b, len(names))
    res = {}
    for s in range(0, len(names), chunk):
        part = names[s:s + chunk]
        outs, _ = E.generate(P, q_ids, [spec[n] for n in part], D.MAXNEW[c["instr"]])
        for n, (txt, hit, nt) in zip(part, outs):
            r = dict(text=txt, hit_eos=hit, ntok=nt)
            if n == "DS":
                r["donor"] = DONOR[c["lang"]]
                r["follow_donor"] = D.lang_is(txt, DONOR[c["lang"]])
            r["follow"] = D.follow(c["instr"], c["lang"], c["code"], txt, hit)
            if c["instr"] == "LANG":
                r["labels"] = D.lang_labels(txt)
            res[n] = r
    torch.cuda.synchronize()
    TM["gen"] = time.time() - tg0
    TM["chunk"] = chunk
    return res


def process_shard(mk, draw, L, instr):
    tag = f"{mk}_d{draw}_L{L}_{instr}"
    outf = out_root / f"{tag}.jsonl"
    scr = out_root / f"screen_{mk}_L{L}_{instr}.json"
    scr1 = out_root / f"screen_{mk}_L{L}_{instr}.json"
    if draw >= 2 and scr1.exists() and not json.load(open(scr1))["testable"] and not a.no_screen:
        print("skip (draw-1 screen UNTESTABLE, draws 2-3 of the cell not run)", tag, flush=True)
        return True
    meta, _ = items(mk)
    ctxs = [c for c in meta["contexts"] if c["draw"] == draw and c["L"] == L and c["instr"] == instr]
    arms = a.arms.split(",") if a.arms else ALL_ARMS[instr]
    if instr != "LANG":
        arms = [x for x in arms if x != "DS"]
    done = {}
    if outf.exists():
        for line in open(outf):
            r = json.loads(line)
            done[r["cid"]] = r
    groups = {}
    for c in ctxs:
        groups.setdefault(c["j"], []).append(c)
    js = sorted(groups)
    if a.limit:
        js = js[:a.limit]
    E = engine(mk)
    screen_done = scr.exists()
    f = open(outf, "a")
    t0 = time.time()
    for j in js:
        if STOP["flag"]:
            return False
        g = sorted(groups[j], key=lambda c: D.LANGS.index(c["lang"]) if c["lang"] else 0)
        if all(c["cid"] in done for c in g):
            continue
        t1 = time.time()
        P, ST = {}, {}
        for c in g:
            sys_ids, docs_ids, q_ids = ctx_arrays(mk, c)
            ids = sys_ids + docs_ids
            tp0 = time.time()
            P[c["cid"]] = E.prefill(ids, n_head=len(sys_ids), kmax=max(math.ceil(0.10 * len(ids)), 128))
            torch.cuda.synchronize()
            TM["prefill"] = time.time() - tp0
            ST[c["cid"]] = E.states_of(P[c["cid"]]["cache"], E.lin) if instr == "LANG" else None
        # LANG: donor of fr = de's state, of de = es's, of es = fr's (states cloned above; KV kept per host until its arms ran)
        for c in g:
            cid = c["cid"]
            donor = None
            if instr == "LANG":
                dl = DONOR[c["lang"]]
                donor = ST[next(x["cid"] for x in g if x["lang"] == dl)]
            _, _, q_ids = ctx_arrays(mk, c)
            res = run_context(E, c, P[cid], donor, arms, q_ids)
            row = dict(cid=cid, model=mk, draw=draw, L=L, instr=instr, lang=c["lang"], j=j, b=P[cid]["b"], arms=res, sec=round(time.time() - t1, 1), tm={k: round(v, 2) for k, v in TM.items()})
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            done[cid] = row
            P[cid]["cache"] = None
            torch.cuda.empty_cache()
        print(f"{tag} j={j} ctx={len(done)}/{len(ctxs)} sec={time.time() - t1:.1f} elapsed={time.time() - t0:.0f}", flush=True)
        if draw == 1 and not screen_done and not a.no_screen and len(done) >= D.SCREEN_N and "FULL" in arms:
            sc = D.screen_contexts(ctxs)
            vals = [done[x]["arms"]["FULL"]["follow"] for x in sc if x in done and (instr != "END" or done[x]["arms"]["FULL"]["hit_eos"])]   # END: capped replies excluded (registered)
            if len(vals) >= (D.SCREEN_N if instr != "END" else 8):
                fol = float(np.mean(vals))
                scr.write_text(json.dumps(dict(model=mk, L=L, instr=instr, n=len(vals), full_follow=fol, testable=fol >= 0.8)))
                screen_done = True
                print(f"SCREEN {tag}: FULL follow {fol:.3f} on {len(vals)} -> {'testable' if fol >= 0.8 else 'UNTESTABLE (rest of cell not run)'}", flush=True)
                if fol < 0.8:
                    return True
    f.close()
    return True


shards = [s.split(":") for s in a.shards.split(",")]
rc = 0
for mk, draw, L, instr in shards:
    if datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        print("past the deadline: no new shard", flush=True)
        break
    ok = process_shard(mk, int(draw), int(L), instr)
    if not ok:
        rc = 10
        break
print("exit", rc, flush=True)
sys.exit(rc)
