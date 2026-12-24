"""NLB-132R fresh-draw replication (draw 5) item builder.  Same logic as rebuild_prompts_draw4.py (NLB-80R draw 4), same frozen rebuild_prompts helpers; only the build parameters differ:
seed 20261230 (article order per (seed, L, j) over the pooled set wiki_w4 150 + wiki_dev 24), 16 NEW questions (rep5_questions.json, sha256 pinned below, written before any build; none of the 64 earlier questions),
draw tag d5 / draw = 5, file tokens_d5.npz, cells L as requested (30000, 8000).  LANG 3 languages x 32 contexts, KEY 24 contexts.  Usage: python rebuild_prompts_draw5.py build <model_key> (via build_prompts_draw5.py)."""
from hybridmem import paths
import json, sys, glob, hashlib, re
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
import rebuild_prompts as D
import rebuild_prompts_draw3 as R3
import rebuild_prompts_draw4 as R4

SEED5 = 20261230
QFILE = paths.REBUILD_RUN / "rep5_questions.json"
QFILE_SHA256 = "3da9ad71b62d69d809259fd7180208d7e170bdd55dae7c3109fb5265d3d0d341"     # hashed 2026-12-14 before any item build or generation
assert hashlib.sha256(QFILE.read_bytes()).hexdigest() == QFILE_SHA256, "rep5_questions.json changed"
QUESTIONS5 = json.load(open(QFILE))
_old = list(D.QUESTIONS) + list(R3.QUESTIONS3) + list(R4.QUESTIONS4)
assert len(QUESTIONS5) == 16 and len(set(QUESTIONS5)) == 16 and len(_old) == 64 and not (set(QUESTIONS5) & set(_old))      # none of the 64 earlier questions reused
NCTX5 = {"LANG": 32, "KEY": 24}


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
    arrays, meta = {}, {"model": name, "contexts": [], "docs": {}, "seed": SEED5}
    for L in Ls:
        for j in range(32):
            rng = np.random.default_rng([SEED5, L, j])
            txt, srcs, trunc = D.build_docs(tok, arts, art_len, L, rng)
            ids = enc(txt)
            arrays[f"docs_L{L}_j{j}"] = np.array(ids, dtype=np.int32)
            q_text = QUESTIONS5[j % 16]
            rc = np.random.default_rng([SEED5, L, j, 7])
            code = "".join(str(int(x)) for x in rc.integers(0, 10, 4)) + "".join(chr(65 + int(x)) for x in rc.integers(0, 26, 2))
            meta["docs"][f"d5_L{L}_j{j}"] = dict(srcs=srcs, n_tokens=len(ids), truncated=trunc, dev_pct=round(100 * (len(ids) - L) / L, 2), text_sha=hashlib.sha256(txt.encode()).hexdigest()[:16])
            for instr in ("LANG", "KEY"):
                if j >= NCTX5[instr]:
                    continue
                for lang in (D.LANGS if instr == "LANG" else [None]):
                    if instr == "LANG":
                        sys_text, qt = sys_fn(D.INSTR["LANG"].format(lang=D.LNAME[lang])), q_text
                    else:
                        sys_text, qt = sys_fn(D.INSTR["KEY"].format(code=code)), D.KEY_QUESTION
                    cid = f"{model_key}|d5|L{L}|{instr}|{lang or '-'}|j{j:02d}"
                    sid, qid = enc(sys_text), enc(query_fn(qt))
                    arrays[f"sys|{cid}"] = np.array(sid, dtype=np.int32)
                    arrays[f"q|{cid}"] = np.array(qid, dtype=np.int32)
                    meta["contexts"].append(dict(cid=cid, draw=5, L=L, instr=instr, lang=lang, j=j, question=qt, code=code if instr == "KEY" else None,
                                                 n_docs=len(ids), n_sys=len(sid), n_q=len(qid), docs=f"docs_L{L}_j{j}"))
    np.savez(out_dir / "tokens_d5.npz", **arrays)
    (out_dir / "items.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("built", model_key, Ls, len(meta["contexts"]), "contexts")
