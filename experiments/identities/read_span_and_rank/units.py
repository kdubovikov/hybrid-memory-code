"""pub41 ZN2 data: NLL documents (fresh Wikipedia, text only) and the three probe unit sets.  Registration: [record ZN2, not released].  Seeds >= 41200.
Every probe unit = dict(kind, id, src_h, src_d, tail, ...) of token-id lists: `src_h` (host source, BOS first when the tokenizer has one) and `src_d` (content-absent source) are run by prefill, the recurrent
state of the host source is compressed, then `tail` (shared by host and donor, >= 3 tokens) is fed and the readout is taken at its last position.
  fact : ZJ3 / ZM2 fact items, header + 2 demos + "Text: In this story, <fact line>." | "\\nQuestion: <q>" (gap 0: no filler); host fact = counterfactual answer, donor source = another subject's fact.
         M = logit(cf) - logit(true).
  topic: ZM2 topic items (10 classes, demo prefix + "Text: <passage>" | "\\nTopic:"); donor source = the pair's other passage.  M = lm[host topic] - lm[donor topic].
  lang : ZM4-Olmo demonstrated-language items (fr / de passage, 4 sentences, no instruction | "\\n\\n" + title + "\\n\\n"); donor source = the same-topic English passage.  M = lm[L] - lm[en].
NLL documents: pilot = articles 0-15, draw d1 = 16-143, d2 = 144-271 of wiki_zn2.json (pub41_zn2_build.py)."""
from __future__ import annotations
from hybridmem import paths
import json, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem import late_block_swap_units as ZD   # noqa: E402
from hybridmem.text import topic_paragraphs as TD   # noqa: E402
from hybridmem.text import parallel_passages_en as OD  # noqa: E402

SEED = 41200
P_PREFIX = 128 + 1536 + 1       # tokens needed per document: prefix 1536 + 128 continuation inputs + 1 last target
PREFIX = 1536
CONT = 128
DOC_RANGE = {"pilot": (0, 16), "d1": (16, 144), "d2": (144, 272)}


def docs(which, tok):
    """list of dict(id, ids): BOS (if any) + article tokens, truncated to exactly PREFIX + CONT + 1 tokens (asserted long enough)."""
    arts = json.load(open(paths.DATA / "wikipedia" / "rank_documents.json"))
    a, b = DOC_RANGE[which]
    out = []
    for i in range(a, b):
        ids = ZD.enc(tok, arts[i]["text"])
        assert len(ids) >= PREFIX + CONT + 1, (i, len(ids))
        out.append(dict(id=f"W{i}", title=arts[i]["title"], ids=ids[:PREFIX + CONT + 1]))
    return out


def cont_ids(tok, s):
    """token ids of a string as it would be tokenised in the middle of a text (tokenise 'x' + s, drop the first token)."""
    a = list(tok("x", add_special_tokens=False).input_ids)
    b = list(tok("x" + s, add_special_tokens=False).input_ids)
    assert b[:len(a)] == a, (a, b[:4])
    return b[len(a):]


def fact_units(which, tok):
    import torch
    from hybridmem import softmax_ladder as J
    from hybridmem import state_interpolation as W
    F = J.pool_facts()
    SP = J.split_pool(F)
    facts = {"d1": SP["A"][32:56], "d2": SP["rest"][:24], "pilot": SP["cal"][:16]}[which]
    di = {"d1": 1, "d2": 2, "pilot": 3}[which]
    demos = W.demo_texts(tok, np.random.default_rng(SEED + 100 * di))
    ids = lambda s: torch.tensor(tok(s, add_special_tokens=False).input_ids)[None]   # noqa: E731
    b = ZD.bos_of(tok)
    out = []
    for ii, f in enumerate(facts):
        it = J.build_item(tok, ids, F, f, np.random.default_rng(SEED + 1000 * di + ii), demos, [0])
        if it is None:
            continue
        tail = it["seg2"][0][0].tolist()
        out.append(dict(kind="fact", id=f"F{which}{ii}", subject=it["subject"], rel=it["rel"], true=it["true"], cf=it["cf"], src_h=b + it["seg1_h"][0].tolist(),
                        src_d=b + it["seg1_d"][0].tolist(), tail=tail, ci=int(it["ci"]), ti=int(it["ti"]), cluster=ii))
    assert len(out) >= 16, len(out)
    return out


def topic_units(which, tok):
    key = {"d1": "A", "d2": "B", "pilot": "S"}[which]
    pre = TD.demo_prefix()
    q = cont_ids(tok, "\nTopic:")
    out = []
    for pid, a, b in TD.pairs(key, 16):
        for sfx, host, donor in (("a", a, b), ("b", b, a)):
            out.append(dict(kind="topic", id=f"T{which}{pid}{sfx}", pair=pid, host_topic=host[0], donor_topic=donor[0], host_idx=TD.TOPICS.index(host[0]), donor_idx=TD.TOPICS.index(donor[0]),
                            src_h=ZD.enc(tok, pre + f"Text: {host[2]}"), src_d=ZD.enc(tok, pre + f"Text: {donor[2]}"), tail=q, cluster=len(out) // 2))
    assert len(q) >= 3
    return out


def lang_units(which, tok):
    """units ordered queries-outer, topics-inner (consecutive units never share a passage: the placebo basis of unit i comes from unit i - 1); the host language alternates with (topic + query)."""
    topics = {"d1": [0, 1, 2, 3], "d2": [4, 5, 6, 7], "pilot": [8]}[which]
    qs = list(range(len(OD.QUERIES))) if which != "pilot" else list(range(8))
    out = []
    for qi in qs:
        title = OD.QUERIES[qi][0]
        tail = list(tok("\n\n" + title + "\n\n", add_special_tokens=False).input_ids)
        for t in topics:
            L = "fr" if (t + qi) % 2 == 0 else "de"
            out.append(dict(kind="lang", id=f"L{t}.{qi}.{L}", topic=t, query=qi, host_lang=L, src_h=ZD.enc(tok, OD.passage(t, L)), src_d=ZD.enc(tok, OD.passage(t, "en")), tail=tail, cluster=(t, qi)))
    return out


BUILD = {"fact": fact_units, "topic": topic_units, "lang": lang_units}


def selftest():
    arts = json.load(open(paths.DATA / "wikipedia" / "rank_documents.json"))
    assert len(arts) == 272 and len({a["title"] for a in arts}) == 272
    assert DOC_RANGE["pilot"][1] == DOC_RANGE["d1"][0] and DOC_RANGE["d1"][1] == DOC_RANGE["d2"][0] and DOC_RANGE["d2"][1] == len(arts)
    assert all(len(a["text"]) >= 9500 for a in arts)
    return {"n_articles": len(arts), "OD": OD.selftest()}


if __name__ == "__main__":
    print(selftest())
