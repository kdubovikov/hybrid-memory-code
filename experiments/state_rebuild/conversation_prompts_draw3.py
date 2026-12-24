"""NLB-81 fresh-draw replication (draw 3) item builder.  Same logic and frozen helpers as conversation_prompts.py (NLB-81) and rebuild_prompts.py; ONLY the draw-3 build parameters differ:
document order seed 20261220 (rng [seed, L, j] over the pooled article set wiki_w4 150 + wiki_dev 24, as NLB-30 draw 3 / NLB-80R draw 4), 16 NEW questions (rep81r_questions.json, sha256 pinned below,
hashed before any build or generation; none of the 64 earlier questions reused, asserted), token file tokens_d3.npz, cells q4b 8K Puser1 + Pmid, q9b 8K Pmid; LANG 3 languages x 32 contexts per cell,
KEY 24 and NIAH 24 per model.  Layout, instruction texts, system prompt, placement rules, spans: conversation_prompts.make_context (unchanged).
Usage: python conversation_prompts_draw3.py build <model_key>   -> items_rep3/<model_key>/{items.json,tokens_d3.npz}"""
from hybridmem import paths
import glob, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D       # noqa: E402  (frozen)
import conversation_prompts as RD        # noqa: E402  (frozen)

ROOT = paths.REBUILD_RUN
SEED3 = 20261220
RAND_SEED = 20261221          # random-window seed of the replication (registered); span_selection.RAND_SEED is set to it by the runner
QFILE = ROOT / "rep81r_questions.json"
QFILE_SHA256 = "82ad2625c0ed9cae60033997c19e94bb0cc61be0de6cdf905074abb985be5331"      # hashed before any item build or generation
assert hashlib.sha256(QFILE.read_bytes()).hexdigest() == QFILE_SHA256, "rep81r_questions.json changed"
QUESTIONS3 = json.load(open(QFILE))
_old = list(D.QUESTIONS) + json.load(open(ROOT / "earlier_questions_rep3.json")) + json.load(open(ROOT / "earlier_questions_rep4.json"))
assert len(QUESTIONS3) == 16 and len(set(QUESTIONS3)) == 16 and len(_old) == 64 and len(set(_old)) == 64 and not (set(QUESTIONS3) & set(_old)), "question overlap with the 64 earlier questions"
CELLS = {"q4b": ["Puser1", "Pmid"], "q9b": ["Pmid"]}
NCTX3 = {"LANG": 32, "KEY": 24, "NIAH": 24}


def build(model_key, Ls, out_dir):
    from transformers import AutoTokenizer
    name = D.MODELS[model_key]
    p = glob.glob(D.HUB + "models--" + name.replace("/", "--") + "/snapshots/*")[0]
    tok = AutoTokenizer.from_pretrained(p)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    arts = [dict(a, src=f"w4:{i}") for i, a in enumerate(json.load(open(D.W4)))] + [dict(a, src=f"dev:{i}") for i, a in enumerate(json.load(open(D.DEV)))]
    by_src = {a["src"]: a for a in arts}
    art_len = [len(enc(D.art_text(a))) for a in arts]
    len_by_src = {a["src"]: n for a, n in zip(arts, art_len)}
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = {"model": name, "contexts": [], "docs": {}, "seed": SEED3, "cells": CELLS[model_key]}
    arrays = {}
    for L in Ls:
        for j in range(32):
            rng = np.random.default_rng([SEED3, L, j])
            txt, srcs, trunc = D.build_docs(tok, arts, art_len, L, rng)
            sel = [by_src[s] for s in srcs]
            alen = [len_by_src[s] for s in srcs]
            q_text = QUESTIONS3[j % 16]
            rc = np.random.default_rng([SEED3, L, j, 7])
            code = "".join(str(int(x)) for x in rc.integers(0, 10, 4)) + "".join(chr(65 + int(x)) for x in rc.integers(0, 26, 2))
            rn = np.random.default_rng([SEED3, L, j, 8])
            vcode = "".join(str(int(x)) for x in rn.integers(0, 10, 4)) + "".join(chr(65 + int(x)) for x in rn.integers(0, 26, 2))
            meta["docs"][f"d3_L{L}_j{j}"] = dict(srcs=srcs, art_tokens=sum(alen), dev_pct=round(100 * (sum(alen) - L) / L, 2), text_sha=hashlib.sha256(txt.encode()).hexdigest()[:16])
            todo = []
            if j < NCTX3["LANG"]:
                todo += [("LANG", pos, lang) for pos in CELLS[model_key] for lang in D.LANGS]
            if j < NCTX3["KEY"]:
                todo.append(("KEY", "Psys", None))
            if j < NCTX3["NIAH"]:
                todo.append(("NIAH", "Pdoc50", None))
            for instr, pos, lang in todo:
                qt = q_text if instr == "LANG" else (D.KEY_QUESTION if instr == "KEY" else RD.NIAH_QUESTION)
                ids, b, spans, _ = RD.make_context(tok, model_key, sel, alen, None, pos, instr, lang, code if instr == "KEY" else vcode, qt, L)
                cid = f"{model_key}|d3|L{L}|{pos}|{instr}|{lang or '-'}|j{j:02d}"
                arrays[f"ids|{cid}"] = np.array(ids, dtype=np.int32)
                meta["contexts"].append(dict(cid=cid, draw=3, L=L, pos=pos, instr=instr, lang=lang, j=j, question=qt, code=(code if instr == "KEY" else vcode if instr == "NIAH" else None),
                                             b=b, n_ids=len(ids), n_docs=len(sel), spans=spans))
    np.savez(out_dir / "tokens_d3.npz", **arrays)
    (out_dir / "items.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("built", model_key, Ls, len(meta["contexts"]), "contexts")


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], [8000], ROOT / "items_rep3" / sys.argv[2])
