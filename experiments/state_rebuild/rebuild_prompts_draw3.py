"""NLB-30 fresh-draw replication (draw 3) item builder.  Uses the frozen rebuild_prompts helpers unchanged (layout, template check, document builder, instruction texts, KEY question).
Draw 3: article order seed 20261215 over the pooled article set (wiki_w4 150 + wiki_dev 24), 16 new questions, LANG 3 languages x 32 contexts and KEY 24 contexts per cell.
Cells: q4b 8K; q9b 8K, 16K, 30K.  Usage: python rebuild_prompts_draw3.py build <model_key> <comma L list>"""
from hybridmem import paths
import json, sys, glob, hashlib
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D

SEED3 = 20261215
QUESTIONS3 = [  # 16 new neutral English questions about the documents (none of the frozen 32 reused), hashed before any generation
    "In a couple of sentences, what is the second-to-last article about?",
    "Which article above would you recommend reading first, and why? Keep it short.",
    "Name one thing mentioned above that happened before the year 1900, if any.",
    "Summarize the main point of the third article above in two sentences.",
    "What is one surprising detail in the last article above?",
    "Describe in a few sentences how the first and second articles above are related, if at all.",
    "Which person mentioned above seems the most influential? Explain briefly.",
    "What would be a good title for the whole collection of text above? Justify it in one sentence.",
    "Explain one technical term from the articles above in simple words.",
    "Which article above has the most specific numbers, and what do they describe?",
    "Give a one-sentence summary of each of the first two articles above.",
    "What country or region is most discussed above, and in what context?",
    "Pick one article above and say what a reader could do with that knowledge.",
    "What is the tone of the last article above? Give a short answer.",
    "List two facts from the text above that you could verify elsewhere.",
    "Which article above would be hardest to summarize in one sentence? Say why, briefly.",
]
assert len(QUESTIONS3) == 16 and not (set(QUESTIONS3) & set(D.QUESTIONS))
NCTX3 = {"LANG": 32, "KEY": 24}


def build(model_key, Ls, out_dir):
    from transformers import AutoTokenizer
    name = D.MODELS[model_key]
    p = glob.glob(D.HUB + "models--" + name.replace("/", "--") + "/snapshots/*")[0]
    tok = AutoTokenizer.from_pretrained(p)
    D.check_template(tok, model_key)
    sys_fn, query_fn = D.layout(tok, model_key)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    arts = [dict(a, src=f"w4:{i}") for i, a in enumerate(json.load(open(D.W4)))] + [dict(a, src=f"dev:{i}") for i, a in enumerate(json.load(open(D.DEV)))]
    art_len = [len(enc(D.art_text(a))) for a in arts]
    out_dir.mkdir(parents=True, exist_ok=True)
    arrays, meta = {}, {"model": name, "contexts": [], "docs": {}, "seed": SEED3}
    for L in Ls:
        for j in range(32):
            rng = np.random.default_rng([SEED3, L, j])
            txt, srcs, trunc = D.build_docs(tok, arts, art_len, L, rng)
            ids = enc(txt)
            arrays[f"docs_L{L}_j{j}"] = np.array(ids, dtype=np.int32)
            q_text = QUESTIONS3[j % 16]
            rc = np.random.default_rng([SEED3, L, j, 7])
            code = "".join(str(int(x)) for x in rc.integers(0, 10, 4)) + "".join(chr(65 + int(x)) for x in rc.integers(0, 26, 2))
            meta["docs"][f"d3_L{L}_j{j}"] = dict(srcs=srcs, n_tokens=len(ids), truncated=trunc, dev_pct=round(100 * (len(ids) - L) / L, 2), text_sha=hashlib.sha256(txt.encode()).hexdigest()[:16])
            for instr in ("LANG", "KEY"):
                if j >= NCTX3[instr]:
                    continue
                for lang in (D.LANGS if instr == "LANG" else [None]):
                    if instr == "LANG":
                        sys_text, qt = sys_fn(D.INSTR["LANG"].format(lang=D.LNAME[lang])), q_text
                    else:
                        sys_text, qt = sys_fn(D.INSTR["KEY"].format(code=code)), D.KEY_QUESTION
                    cid = f"{model_key}|d3|L{L}|{instr}|{lang or '-'}|j{j:02d}"
                    sid, qid = enc(sys_text), enc(query_fn(qt))
                    arrays[f"sys|{cid}"] = np.array(sid, dtype=np.int32)
                    arrays[f"q|{cid}"] = np.array(qid, dtype=np.int32)
                    meta["contexts"].append(dict(cid=cid, draw=3, L=L, instr=instr, lang=lang, j=j, question=qt, code=code if instr == "KEY" else None,
                                                 n_docs=len(ids), n_sys=len(sid), n_q=len(qid), docs=f"docs_L{L}_j{j}"))
    np.savez(out_dir / "tokens_d3.npz", **arrays)
    (out_dir / "items.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("built", model_key, Ls, len(meta["contexts"]), "contexts")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], [int(x) for x in sys.argv[3].split(",")], paths.REBUILD_RUN / "items_rep3" / sys.argv[2])
    elif sys.argv[1] == "hash_questions":
        print(hashlib.sha256(json.dumps(QUESTIONS3, ensure_ascii=False).encode()).hexdigest())
