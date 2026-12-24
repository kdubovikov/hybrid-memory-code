"""NLB-81 post-hoc audit (not frozen; uses the frozen span_selection unchanged): WHERE does GATE5 put its windows?  Qwen3.5-4B 8K, draw 1, 24 contexts for each of Psys / Puser1 / Pmid (French host first, in (j, language) order).
Re-runs the FULL prefill with gate capture and the GATE5 window selection (same code and budget as the grid) and classifies every window token by category: instruction span, other ROLE tokens (system turn / instruction user turn),
document-turn headers ('Here is document i:'), turn-boundary template tokens (<|im_start|>, role word, <|im_end|> and newline), assistant acks, document body, final tail.  Same for the random-window arm and the uniform baseline.
Reads no generated outcome."""
import json, sys, math
from pathlib import Path
import numpy as np, torch
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D
import conversation_prompts as RD
from span_selection import RPEngine, norm_spans, n_tok, rand_windows, WIN

out = sys.argv[1]
E = RPEngine(D.MODELS["q4b"], "fp32")
root = RD.ROOT / "items" / "q4b"
meta = json.load(open(root / "items.json")); z = np.load(root / "tokens_d1.npz")
IM_S, IM_E = E.tok.convert_tokens_to_ids("<|im_start|>"), E.tok.convert_tokens_to_ids("<|im_end|>")
NL = E.tok.encode("\n", add_special_tokens=False)[0]
CATS = ["instruction", "role_other", "doc_header", "turn_boundary", "ack", "doc_body", "tail"]


def categorise(ids, c, b):
    sp = c["spans"]
    cat = np.full(b, "doc_body", dtype=object)
    for a, e in sp["docs"]:
        cat[a:a + 8] = "doc_header"          # '<|im_start|>user\nHere is document i:' occupies about 8 tokens
    # ack turns = assistant turns: from <|im_start|>assistant to <|im_end|>
    i = 0
    while i < b:
        if ids[i] == IM_S and ids[i + 1:i + 2] and E.tok.decode(ids[i + 1:i + 2]) == "assistant":
            j = i
            while j < b and ids[j] != IM_E:
                j += 1
            cat[i:min(j + 2, b)] = "ack"
            i = j
        i += 1
    for r in sp["role"]:
        cat[r[0]:r[1]] = "role_other"
    # turn-boundary tokens: <|im_start|>, the role word, the newline after it, <|im_end|>, newline after it
    for p in range(b):
        if ids[p] == IM_S:
            cat[p:p + 3] = "turn_boundary"
        if ids[p] == IM_E:
            cat[p:p + 2] = "turn_boundary"
    cat[sp["instr"][0]:sp["instr"][1]] = "instruction"
    k5 = math.ceil(0.05 * b)
    cat[b - k5:b] = "tail"
    return cat


rows = []
for pos in ("Psys", "Puser1", "Pmid"):
    cs = sorted([c for c in meta["contexts"] if c["draw"] == 1 and c["L"] == 8000 and c["instr"] == "LANG" and c["pos"] == pos], key=lambda c: (c["j"], D.LANGS.index(c["lang"])))[:24]
    for c in cs:
        ids = z[f"ids|{c['cid']}"].tolist(); b = c["b"]
        P = E.prefill_rp(ids[:b], gates=True)
        k5 = math.ceil(0.05 * b)
        role = norm_spans([tuple(r) for r in c["spans"]["role"]])
        total = n_tok(norm_spans(role + [(b - k5, b)]))
        n_win = max(1, int(round((total - k5) / WIN)))
        gw = E.gate_windows(P, n_win, b - k5)
        rw = rand_windows(b - k5, n_win, c["cid"])
        cat = categorise(ids, c, b)
        def prof(spans):
            n = n_tok(spans)
            cnt = {k: 0 for k in CATS}
            for a, e in spans:
                for t in range(a, e):
                    cnt[cat[t]] += 1
            return {k: v / max(n, 1) for k, v in cnt.items()}
        per_group = {str(g): prof(w) for g, w in gw.items()}
        # share of the instruction span covered, and the window-centre distance to the instruction span
        rows.append(dict(cid=c["cid"], pos=pos, gate_by_group=per_group, rand=prof(rw),
                         uniform={k: float((cat[:b - k5] == k).mean()) for k in CATS}, instr_len=c["spans"]["instr"][1] - c["spans"]["instr"][0], b=b))
        P["cache"] = None; P["cap"] = None; torch.cuda.empty_cache()
        print("done", c["cid"], flush=True)
summ = {}
for pos in ("Psys", "Puser1", "Pmid"):
    rs = [r for r in rows if r["pos"] == pos]
    g = {k: float(np.mean([np.mean([v[k] for v in r["gate_by_group"].values()]) for r in rs])) for k in CATS}
    gg = {grp: {k: float(np.mean([r["gate_by_group"][grp][k] for r in rs])) for k in CATS} for grp in rs[0]["gate_by_group"]}
    summ[pos] = dict(n=len(rs), gate_mean_over_groups=g, gate_by_group=gg, rand={k: float(np.mean([r["rand"][k] for r in rs])) for k in CATS}, uniform={k: float(np.mean([r["uniform"][k] for r in rs])) for k in CATS})
Path(out).write_text(json.dumps(dict(summary=summ, rows=rows), indent=1))
print(json.dumps({p: {k: {kk: round(vv, 3) for kk, vv in v.items()} for k, v in s.items() if k in ("gate_mean_over_groups", "rand", "uniform")} for p, s in summ.items()}, indent=1))
