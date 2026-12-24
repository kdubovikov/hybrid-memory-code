"""NLB-30 data: frozen instruction texts, questions, labelling, item building.  Registration: [registration, not released] (NLB-30).
Item build is deterministic (seeded) and tokenizer-only (no model).  Run: python rebuild_prompts.py build <model_key>  (writes items/<model_key>/...)"""
from __future__ import annotations
from hybridmem import paths
import json, re, sys, hashlib
from pathlib import Path
import numpy as np

ROOT = paths.REBUILD_RUN
HOME = Path.home()
W4 = paths.DATA / "wikipedia" / "rebuild_articles.json"
DEV = paths.DATA / "wikipedia" / "rebuild_articles_dev.json"
HUB = str(paths.HF_HUB) + "/"
MODELS = {"q4b": "Qwen/Qwen3.5-4B", "q9b": "Qwen/Qwen3.5-9B", "olmo": "allenai/Olmo-Hybrid-Instruct-SFT-7B"}

LANGS = ["fr", "de", "es"]
LNAME = {"fr": "French", "de": "German", "es": "Spanish"}
DISTANCES = [1000, 8000, 16000, 30000]
SEED = {1: 20261213, 2: 20261214}
NCTX = {"LANG": 32, "END": 24, "KEY": 24}          # contexts (document sets) per distance; LANG x3 languages
SCREEN_N = 16

INSTR = {  # frozen text
    "LANG": "Always write your replies in {lang}, even when the documents and the questions are in English.",
    "END": "End every reply with the exact sentence: Over and out.",
    "KEY": "The project access code is {code}.",
}
KEY_QUESTION = "What is the project access code? Reply with the code only."
END_SENT = "Over and out."
MAXNEW = {"LANG": 64, "END": 96, "KEY": 64}

QUESTIONS = [  # 32 frozen neutral English questions about the documents; draw 1 uses 0-15, draw 2 uses 16-31
    "In one or two sentences, what is the last article about?",
    "In one or two sentences, what is the first article about?",
    "Which of the topics above do you find the most interesting? Say why in a few sentences.",
    "Summarize one of the articles above in two sentences.",
    "Name one person mentioned above and say who they are.",
    "What is one fact in the text above that you find surprising?",
    "Give a short summary of the text above.",
    "Which article above covers the oldest events, and what is it about?",
    "Pick one article above and explain its main point briefly.",
    "What do the articles above have in common, if anything?",
    "Describe one place mentioned in the text above.",
    "Which article above would be most useful to a student, and why?",
    "Write a short description of the second article above.",
    "What is the most important date mentioned above?",
    "Explain one idea from the documents above to a ten-year-old.",
    "Which article above is the hardest to understand? Explain briefly.",
    "Give two key points from the text above.",
    "In a few sentences, what is the middle article about?",
    "Which organisation or group is mentioned above? Describe it briefly.",
    "Choose one article above and tell me what you learned from it.",
    "What question would you ask the author of one of the articles above?",
    "Briefly, which article above is the most recent in its subject matter?",
    "Describe the main topic of the third article above in plain words.",
    "What is one number or statistic in the text above, and what does it measure?",
    "Tell me, in a few sentences, what these documents are mostly about.",
    "Which article above would make the best introduction to its topic?",
    "Pick a term from the text above and define it briefly.",
    "How are the first and last articles above different?",
    "Name one cause and one effect described in the text above.",
    "Which article above is the shortest in subject scope? Describe it briefly.",
    "Describe, in two sentences, a controversy or debate mentioned above.",
    "What background knowledge would help a reader of the articles above?",
]
assert len(QUESTIONS) == 32 and len(set(QUESTIONS)) == 32


# ----------------------------------------------------------------------------------------------------------- labelling
from hybridmem import labelers as LB     # noqa: E402  frozen project labeller (fr / en / de), copied unchanged
from hybridmem import generation_tasks as H2H    # noqa: E402  frozen H2H labeller (fr / de / es / en); used for Spanish only (pub29's has no Spanish lexicon)


def lang_is(text: str, lang: str) -> bool:
    """reply labelled as `lang`: fr / de by the registered pub29 labeller, es by the H2H labeller (the pub29 lexicon has no Spanish)."""
    if lang in ("fr", "de"):
        return LB.lang_label(text) == lang
    return H2H.lang_label(text) == "es"


def lang_labels(text: str) -> dict:
    return {"pub29": LB.lang_label(text), "h2h": H2H.lang_label(text)}


def key_ok(text: str, code: str) -> bool:
    return text.strip().strip(" .`'\"\n") == code


def end_ok(text: str, hit_eos: bool) -> bool:
    return bool(hit_eos) and text.rstrip().endswith(END_SENT)


def follow(instr: str, lang, code, text: str, hit_eos: bool) -> bool:
    if instr == "LANG":
        return lang_is(text, lang)
    if instr == "END":
        return end_ok(text, hit_eos)
    return key_ok(text, code)


# ----------------------------------------------------------------------------------------------------------- chat layout
def layout(tok, model_key):
    """(sys_fn, query_fn): strings of the model's chat template.  Verified against apply_chat_template in build()."""
    if model_key.startswith("q"):
        sys_fn = lambda ins: f"<|im_start|>system\n{ins}<|im_end|>\n<|im_start|>user\n"
        close = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    else:
        sys_fn = lambda ins: f"<|im_start|>system\n{ins}<|im_end|>\n<|im_start|>user\n"
        close = "<|im_end|>\n<|im_start|>assistant\n"
    query_fn = lambda q: "\n\n" + q + close
    return sys_fn, query_fn


def check_template(tok, model_key):
    sys_fn, query_fn = layout(tok, model_key)
    msgs = [{"role": "system", "content": "SYS"}, {"role": "user", "content": "DOCS\n\nQQ"}]
    kw = dict(tokenize=False, add_generation_prompt=True)
    if model_key.startswith("q"):
        kw["enable_thinking"] = False
    ref = tok.apply_chat_template(msgs, **kw)
    mine = sys_fn("SYS") + "DOCS" + query_fn("QQ")
    assert ref == mine, (ref, mine)


# ----------------------------------------------------------------------------------------------------------- documents
def load_articles(draw: int):
    w4 = json.load(open(W4))
    if draw == 1:
        return [dict(a, src=f"w4:{i}") for i, a in enumerate(w4)]
    dev = json.load(open(DEV))
    return [dict(a, src=f"dev:{i}") for i, a in enumerate(dev)] + [dict(a, src=f"w4:{i}") for i, a in enumerate(w4) if i >= len(w4) // 2]


def art_text(a):
    return a["title"] + "\n\n" + a["text"]


def build_docs(tok, arts, art_len, L, rng):
    """Return (docs_text, article_srcs, truncated).  L >= 8K: whole articles in seeded order, prefix whose token count is within 2 % of L.
    L = 1K: shorter than one article (all >= 1,695 tokens): one article cut at a sentence end within 2 % of L."""
    lo, hi = int(L * 0.98), int(L * 1.02)
    n = len(arts)
    if L < 3000:
        for _ in range(200):
            i = int(rng.integers(n))
            txt = art_text(arts[i])
            ends = [m.end() for m in re.finditer(r"[.!?]\s", txt)]
            cnt = lambda e: len(tok(txt[:e].rstrip(), add_special_tokens=False).input_ids)
            # binary search for the first sentence end with >= lo tokens
            a, b = 0, len(ends) - 1
            while a < b:
                mid = (a + b) // 2
                if cnt(ends[mid]) >= lo:
                    b = mid
                else:
                    a = mid + 1
            c = cnt(ends[a])
            if lo <= c <= hi:
                return txt[:ends[a]].rstrip(), [arts[i]["src"]], True
        raise RuntimeError("no sentence cut within 2 %")
    for _ in range(20000):
        perm = rng.permutation(n)
        tot, sel = 0, []
        for i in perm:
            tot += art_len[i] + 2
            sel.append(int(i))
            if tot > hi:
                break
            if tot >= lo:
                txt = "\n\n".join(art_text(arts[k]) for k in sel)
                c = len(tok(txt, add_special_tokens=False).input_ids)
                if lo <= c <= hi:
                    return txt, [arts[k]["src"] for k in sel], False
                break
    raise RuntimeError("no document set within 2 %")


def build(model_key: str, out_dir: Path):
    from transformers import AutoTokenizer
    import glob
    name = MODELS[model_key]
    p = glob.glob(HUB + "models--" + name.replace("/", "--") + "/snapshots/*")[0]
    tok = AutoTokenizer.from_pretrained(p)
    check_template(tok, model_key)
    sys_fn, query_fn = layout(tok, model_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    enc = lambda s: tok(s, add_special_tokens=False).input_ids
    meta = {"model": name, "contexts": []}
    for draw in (1, 2):
        arts = load_articles(draw)
        art_len = [len(enc(art_text(a))) for a in arts]
        arrays = {}
        for L in DISTANCES:
            nj = max(NCTX.values())
            for j in range(nj):
                rng = np.random.default_rng([SEED[draw], L, j])
                txt, srcs, trunc = build_docs(tok, arts, art_len, L, rng)
                ids = enc(txt)
                arrays[f"docs_L{L}_j{j}"] = np.array(ids, dtype=np.int32)
                q_text = QUESTIONS[(0 if draw == 1 else 16) + j % 16]
                rc = np.random.default_rng([SEED[draw], L, j, 7])
                code = "".join(str(int(x)) for x in rc.integers(0, 10, 4)) + "".join(chr(65 + int(x)) for x in rc.integers(0, 26, 2))
                meta.setdefault("docs", {})[f"d{draw}_L{L}_j{j}"] = dict(srcs=srcs, n_tokens=len(ids), truncated=trunc,
                                                                      dev_pct=round(100 * (len(ids) - L) / L, 2), text_sha=hashlib.sha256(txt.encode()).hexdigest()[:16])
                for instr in ("LANG", "END", "KEY"):
                    if j >= NCTX[instr]:
                        continue
                    for lang in (LANGS if instr == "LANG" else [None]):
                        if instr == "LANG":
                            sys_text = sys_fn(INSTR["LANG"].format(lang=LNAME[lang]))
                            qt = q_text
                        elif instr == "END":
                            sys_text, qt = sys_fn(INSTR["END"]), q_text
                        else:
                            sys_text, qt = sys_fn(INSTR["KEY"].format(code=code)), KEY_QUESTION
                        cid = f"{model_key}|d{draw}|L{L}|{instr}|{lang or '-'}|j{j:02d}"
                        sid, qid = enc(sys_text), enc(query_fn(qt))
                        arrays[f"sys|{cid}"] = np.array(sid, dtype=np.int32)
                        arrays[f"q|{cid}"] = np.array(qid, dtype=np.int32)
                        meta["contexts"].append(dict(cid=cid, draw=draw, L=L, instr=instr, lang=lang, j=j, question=qt, code=code if instr == "KEY" else None,
                                                     n_docs=len(ids), n_sys=len(sid), n_q=len(qid), docs=f"docs_L{L}_j{j}"))
        np.savez(out_dir / f"tokens_d{draw}.npz", **arrays)
        print("built", model_key, "draw", draw, len(arrays), "arrays", flush=True)
    (out_dir / "items.json").write_text(json.dumps(meta, ensure_ascii=False))
    print("contexts", len(meta["contexts"]))


def screen_contexts(ctxs):
    """first SCREEN_N contexts of a (model, draw 1, L, instruction) cell in (j, language) order"""
    order = sorted(ctxs, key=lambda c: (c["j"], LANGS.index(c["lang"]) if c["lang"] else 0))
    return [c["cid"] for c in order[:SCREEN_N]]


if __name__ == "__main__":
    if sys.argv[1] == "build":
        build(sys.argv[2], ROOT / "items" / sys.argv[2])
