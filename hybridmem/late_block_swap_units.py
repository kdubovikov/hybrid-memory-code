"""pub40 ZM2 data (tokenizer only, no model): host / donor token sequences for the four first-token variables.  Registration: [record ZM2, not released].
Every unit = dict(kind, host, donor, ...): `host` and `donor` are full token-id lists (BOS first when the tokenizer has one) whose LAST token is the read position (the swap is applied to the cache that
has consumed everything before it; both sequences end in the same tokens, asserted); the readout parameters are in the unit.  Variables:
  lang  (reply-level policy; ZK1 / ZL1-Olmo demonstrated-language setup, ZC3 data): context = a 4-sentence passage in one language (no instruction) + "\\n\\n" + title + "\\n\\n";
        host passage in the host language, donor = the same topic in the other language.  Class readout = SIB-200 token classes (hybridmem.language_classes, S sets).
  list  (lookup; base-model compatible re-statement of the ZJ1 list protocol): two demonstrations that copy a 10-item context one item per line, then the test context and the copy
        of its first k items; host read after k = 2 items (next item = item 3), donors read after k = 4 and k = 6 items of the same prompt; push = logit(donor next item) - logit(host next).
  fact  (keyed lookup; ZJ3 / ZK4 items): header + 2 demos + "Text: In this story, <fact line>." + 128 filler tokens + "Question: ..."; host fact = counterfactual answer, donor = another subject's fact;
        push = logit(true answer) - logit(cf answer) (donor-ward = the cf answer is not supported by the state any more).
  topic (fallback policy variable; ZK4 / ZL3 topic arm at gap 0): demo prefix + "Text: <passage>" + "\\nTopic:"; ten-class log-mass readout.
Seeds >= 40200."""
from __future__ import annotations
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from hybridmem.text import list_prompts as ZF  # noqa: E402
from hybridmem.text import topic_paragraphs as TD  # noqa: E402
from hybridmem.text import parallel_passages as ZC  # noqa: E402

SEED = 40200
SEED_LIST = {"d1": 40210, "d2": 40220, "pilot": 40290}
LANG_TOPICS = {"d1": [0, 1, 2, 3], "d2": [4, 5, 6, 7], "pilot": [8]}
LANG_DIRS = ("fr2de", "de2fr")      # donor fr / host de ; donor de / host fr
LIST_K_HOST, LIST_K_DONORS = 2, (4, 6)
LIST_HEAD = "Copy the items from each text, one per line, in the order they appear.\n\n"
FACT_GAP = 128
TAIL_CHECK = 1                       # lang / fact: the read token (the last one) is the same in host and donor (asserted); the number of equal final tokens is stored as `tail_equal`


def bos_of(tok):
    b = getattr(tok, "bos_token_id", None)
    return [] if b is None else [int(b)]


def enc(tok, text, bos=True):
    return (bos_of(tok) if bos else []) + list(tok(text, add_special_tokens=False).input_ids)


def pad_ids(tok):
    """a lone newline as it is tokenised inside a text (tokenise 'x' + s and drop the first token)."""
    a = list(tok("x", add_special_tokens=False).input_ids)
    b = list(tok("x\n", add_special_tokens=False).input_ids)
    assert b[:len(a)] == a, (a, b)
    return b[len(a):]


def tail_equal(a, b):
    n = 0
    while n < min(len(a), len(b)) and a[-1 - n] == b[-1 - n]:
        n += 1
    return n


def align(host, donor, pad, nbos):
    """left-pad (after BOS) the shorter sequence with newline tokens so both have the same length (RetNet applies rotary positions to q and k inside the layer, so a state
    written at other absolute positions would be misaligned at the read).  Returns (host, donor, n_pad_host, n_pad_donor)."""
    d = len(host) - len(donor)
    if d == 0:
        return host, donor, 0, 0
    need = abs(d)
    padseq = (pad * (-(-need // len(pad))))[:need]
    if d > 0:
        return host, donor[:nbos] + padseq + donor[nbos:], 0, need
    return host[:nbos] + padseq + host[nbos:], donor, need, 0


# ------------------------------------------------------------------------------------------------ lang
def lang_units(which, tok):
    out = []
    for ti in LANG_TOPICS[which]:
        fr, de = ZC.CTX[ti]
        for qi, (title, _, _) in enumerate(ZC.QUERIES):
            for dr in LANG_DIRS:
                hl, dl = ("de", "fr") if dr == "fr2de" else ("fr", "de")
                txt = {"fr": fr, "de": de}
                tail = f"\n\n{title}\n\n"
                host = enc(tok, txt[hl] + tail)
                donor = enc(tok, txt[dl] + tail)
                assert host[-TAIL_CHECK:] == donor[-TAIL_CHECK:], (ti, qi, dr)
                out.append(dict(kind="lang", tail_equal=tail_equal(host, donor), id=f"L{ti}.{qi}.{dr}", dir=dr, host_lang=hl, donor_lang=dl, topic=ti, query=qi, host=host, donor=donor,
                                clusters=(ti, qi)))
    return out


# ------------------------------------------------------------------------------------------------ list
def _first_new(tok, prefix_text, item, bos=True):
    """first token of `item` when it follows `prefix_text` (checked: the prefix tokenisation is a prefix of the joint one)."""
    a = enc(tok, prefix_text, bos)
    b = enc(tok, prefix_text + item, bos)
    if b[:len(a)] != a or len(b) == len(a):
        return None
    return b[len(a)]


def list_units(which, tok, n=None):
    seed = SEED_LIST[which]
    n = n or (16 if which == "pilot" else 32)
    rng = np.random.default_rng(seed)
    themes = list(ZF.THEMES)
    out, tries = [], 0
    while len(out) < n * len(LIST_K_DONORS) and tries < 20 * n:
        tries += 1
        i = len(out) // len(LIST_K_DONORS)
        th = themes[i % len(themes)]
        others = [t for t in themes if t != th]
        dth = [others[int(j)] for j in rng.permutation(len(others))[:2]]
        items = [str(x) for x in rng.choice(ZF.THEMES[th], 10, replace=False)]
        fr = int(rng.integers(0, len(ZF.FRAMES)))
        demos = ""
        for t_ in dth:
            di = [str(x) for x in rng.choice(ZF.THEMES[t_], 10, replace=False)]
            demos += f"{ZF.item_ctx(di, int(rng.integers(0, len(ZF.FRAMES))))}\nItems:\n" + "\n".join(di) + "\n\n"
        head = LIST_HEAD + demos + f"{ZF.item_ctx(items, fr)}\nItems:\n"

        def prefix(k):
            return head + "".join(x + "\n" for x in items[:k])
        th_tok = _first_new(tok, prefix(LIST_K_HOST), items[LIST_K_HOST])
        dn_toks = [_first_new(tok, prefix(k), items[k]) for k in LIST_K_DONORS]
        if th_tok is None or any(t is None for t in dn_toks) or len({th_tok, *dn_toks}) != 3:
            continue
        host = enc(tok, prefix(LIST_K_HOST))
        nl = pad_ids(tok)
        donors = [enc(tok, prefix(k)) for k in LIST_K_DONORS]
        if host[-len(nl):] != nl or any(d[-len(nl):] != nl for d in donors):
            continue
        for k, dt, donor in zip(LIST_K_DONORS, dn_toks, donors):
            out.append(dict(kind="list", id=f"S{which}{i}.k{k}", prompt=i, theme=th, k_donor=k, host=host, donor=donor, t_host=th_tok, t_don=dt,
                            host_item=items[LIST_K_HOST], donor_item=items[k], clusters=(i, 0)))
    npr = len({u["prompt"] for u in out})
    assert npr >= min(n, 12), (npr, n)
    return out


# ------------------------------------------------------------------------------------------------ fact
def fact_units(which, tok, nmax=32):
    """items of the fixed ZJ3 split (A for d1, B for d2, cal for the pilot); built through hybridmem.softmax_ladder.build_item on CPU tensors."""
    import torch
    from hybridmem import softmax_ladder as J
    from hybridmem import state_interpolation as W
    F = J.pool_facts()
    SP = J.split_pool(F)
    key = {"d1": "A", "d2": "B", "pilot": "cal"}[which]
    facts = SP[key][: (16 if which == "pilot" else nmax)]
    di = {"d1": 1, "d2": 2, "pilot": 3}[which]
    demos = W.demo_texts(tok, np.random.default_rng(SEED + 100 * di))
    ids = lambda s: torch.tensor(tok(s, add_special_tokens=False).input_ids)[None]   # noqa: E731
    out = []
    for ii, f in enumerate(facts):
        it = J.build_item(tok, ids, F, f, np.random.default_rng(SEED + 1000 * di + ii), demos, [FACT_GAP])
        if it is None:
            continue
        b = bos_of(tok)
        host = b + it["seg1_h"][0].tolist() + it["seg2"][FACT_GAP][0].tolist()
        donor = b + it["seg1_d"][0].tolist() + it["seg2"][FACT_GAP][0].tolist()
        assert host[-TAIL_CHECK:] == donor[-TAIL_CHECK:]
        out.append(dict(kind="fact", id=f"F{key}{ii}", subject=it["subject"], rel=it["rel"], true=it["true"], cf=it["cf"], host=host, donor=donor, ci=int(it["ci"]), ti=int(it["ti"]),
                        clusters=(ii, 0)))
    return out


# ------------------------------------------------------------------------------------------------ topic
def topic_units(which, tok):
    key = {"d1": "A", "d2": "B", "pilot": "S"}[which]
    pre = TD.demo_prefix()
    cont = lambda s: list(tok("x" + s, add_special_tokens=False).input_ids)[len(tok("x", add_special_tokens=False).input_ids):]   # noqa: E731
    q = cont("\nTopic:")
    out = []
    for pid, a, b in TD.pairs(key, 16):
        for sfx, host, donor in (("a", a, b), ("b", b, a)):
            h = enc(tok, pre + f"Text: {host[2]}") + q
            d = enc(tok, pre + f"Text: {donor[2]}") + q
            assert len(q) >= 3 and h[-len(q):] == d[-len(q):]
            out.append(dict(kind="topic", id=f"T{pid}{sfx}", pair=pid, host_topic=host[0], donor_topic=donor[0], host_idx=TD.TOPICS.index(host[0]), donor_idx=TD.TOPICS.index(donor[0]),
                            host=h, donor=d, clusters=(int(pid[2:]) if pid[2:].isdigit() else 0, 0)))
    return out


BUILD = {"lang": lang_units, "list": list_units, "fact": fact_units, "topic": topic_units}
