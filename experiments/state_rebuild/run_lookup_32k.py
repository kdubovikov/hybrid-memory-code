"""NLB-133 SECONDARY arm EPIC512 (registered in the registration record before the first run of this file; added after reading the LinearKV paper (arXiv 2608.11231)).
EPIC-style published position-independent-caching selector applied to replay: the prefix [0, b) is cut into consecutive 512-token chunks (LinearKV's chunk size); the first m tokens of every chunk that
intersects [0, b - ceil(.05 b)) are replayed (same positions in every group of linear layers) plus the 5 % tail; m is set so that the total replayed tokens equal GATE9.1's (k5 + 8 * n_win(9.1)) exactly
(m = floor(extra / n_chunks); the remainder adds one token to the first chunks).  Same frozen items, same decoding and scoring as run_gate_spans.py; rows hold arms = {EPIC512}; analysis pairs them with the main run by cid.
Usage: python run_lookup_32k.py --shards L8:q4b:Puser1,L8:q4b:Pmid,L8:q9b:Pmid,R:q9b:vt32000 --out <dir> [--first N]"""
from __future__ import annotations
import argparse, json, signal, sys, time, datetime
from pathlib import Path
import numpy as np, torch

HERE = Path(__file__).resolve().parent
import large_models as SM       # noqa: E402,F401
import rebuild_prompts as D           # noqa: E402
import gate_spans_prompts as GD            # noqa: E402
from span_selection import norm_spans, n_tok, WIN    # noqa: E402
from gate_spans import budgets      # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--first", type=int, default=None); ap.add_argument("--items-root", default=str(GD.OUT))
a = ap.parse_args()
DEADLINE = datetime.datetime.max.replace(tzinfo=datetime.timezone.utc)     # no deadline (the original runs stopped starting new shards at a fixed time)
STOP = {"flag": False}
signal.signal(signal.SIGUSR1, lambda *x: STOP.update(flag=True))
out_root = Path(a.out); out_root.mkdir(parents=True, exist_ok=True)
ENG, ITEMS = {}, {}
CH = 512


def epic_spans(b, k5, total_extra):
    hi = b - k5
    starts = list(range(0, hi, CH))
    n = len(starts)
    m, rem = divmod(total_extra, n)
    sp = []
    for i, s0 in enumerate(starts):
        mm = m + (1 if i < rem else 0)
        sp.append((s0, min(s0 + mm, hi)))
    spans = norm_spans(sp + [(hi, b)])
    return spans


def engine(mk, precision):
    if (mk, precision) not in ENG:
        ENG.clear(); torch.cuda.empty_cache()
        if precision == "fp32":
            from gate_spans import GFEngine
            ENG[(mk, precision)] = GFEngine(D.MODELS[mk], "fp32")
        else:
            from gate_spans import make_scale_engine
            ENG[(mk, precision)] = make_scale_engine()(D.MODELS[mk], precision)
    return ENG[(mk, precision)]


def items(name):
    if name not in ITEMS:
        root = Path(a.items_root) / name
        ITEMS[name] = (json.load(open(root / "items.json")), np.load(root / "tokens.npz"))
    return ITEMS[name]


def follow(c, txt):
    if c["cell"] == "R":
        return sum(1.0 for o in c["outputs"] if o.lower() in txt.lower()) / len(c["outputs"])
    return D.lang_is(txt, c["lang"]) if c["instr"] == "LANG" else D.key_ok(txt, c["code"])


def process(s):
    kind, mk, tag = s.split(":")
    if kind == "L8":
        name, prec, want = f"l8_{mk}", "fp32", (lambda c: c["instr"] == "LANG" and c["pos"] == tag)
    else:
        name, prec, want = f"ruler_{tag}", "bf16", (lambda c: True)
    outf = out_root / (s.replace(":", "_") + ".jsonl")
    meta, arr = items(name)
    ctxs = sorted([c for c in meta["contexts"] if want(c)], key=lambda c: (c["j"], D.LANGS.index(c["lang"]) if c.get("lang") else 0, c["instr"]))
    if a.first:
        ctxs = ctxs[:a.first]
    done = {json.loads(l)["cid"] for l in open(outf)} if outf.exists() else set()
    E = engine(mk, prec)
    f = open(outf, "a")
    t0 = time.time()
    for c in ctxs:
        if STOP["flag"]:
            return False
        if c["cid"] in done:
            continue
        ids = arr[f"ids|{c['cid']}"].tolist()
        b = c["b"]
        P = E.prefill_rp(ids[:b], gates=False)
        k5 = -(-5 * b // 100)
        sp = c.get("spans") or {}
        role = norm_spans([tuple(r) for r in sp["role"]]) if sp.get("role") else None
        role_tot = n_tok(norm_spans(role + [(b - k5, b)])) if role else None
        n91 = budgets(b, k5, role_tot)["9.1"]
        spans = epic_spans(b, k5, WIN * n91)
        assert n_tok(spans) == k5 + WIN * n91, (n_tok(spans), k5, n91)
        st = E.replay_pg(P, spans)
        outs, _ = E.generate(P, ids[b:], [st], c.get("max_new") or D.MAXNEW["LANG"])
        txt, hit, nt = outs[0]
        row = dict(cid=c["cid"], kind=kind, model=mk, cell=c["cell"], L=c["L"], pos=c.get("pos"), instr=c["instr"], lang=c.get("lang"), j=c["j"], b=b, code=c.get("code"), outputs=c.get("outputs"),
                   arms={"EPIC512": dict(text=txt, hit_eos=hit, ntok=nt, follow=follow(c, txt))}, tokens=n_tok(spans), n_chunks=len(range(0, b - k5, CH)))
        f.write(json.dumps(row, ensure_ascii=False) + "\n"); f.flush()
        P["cache"] = None; P["cap"] = None; torch.cuda.empty_cache()
        print(f"{s} {c['cid']} elapsed={time.time() - t0:.0f}", flush=True)
    f.close()
    return True


rc = 0
for s in a.shards.split(","):
    if datetime.datetime.now(datetime.timezone.utc) > DEADLINE:
        break
    if not process(s):
        rc = 10
        break
print("exit", rc, flush=True)
sys.exit(rc)
