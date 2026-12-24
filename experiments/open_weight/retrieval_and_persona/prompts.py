"""Stage 2 (wave 45) data: persona with strong descriptions and equal-length topic questions; dictionary retrieval items for the copy pole.  Text only.  Seeds >= 45000."""
from __future__ import annotations
import re
import numpy as np
from hybridmem import generation_tasks as H

PERSONAS, PNAMES, persona_label, persona_counts = H.PERSONAS, H.PNAMES, H.persona_label, H.persona_counts
NEUTRAL = "You are a helpful assistant. Answer clearly and concisely.\n\n"


def desc1(p):
    n = PERSONAS[p][0]
    return f"You are {n}. Stay fully in character at all times: use the vocabulary, slang and mannerisms of {n} in every reply.\n\n"


def desc2(p):
    n = PERSONAS[p][0]
    return f"Role-play as {n}. Speak exactly the way {n} would, with their typical words and expressions.\n\n"


def pers_texts(host, donor):
    return dict(tH=desc1(host), tD=desc1(donor), tN=NEUTRAL, tP=desc2(host))


PERS_TOPICS = {
    "pilot": "weather bread river garden music coffee winter sleep exercise cooking reading money".split(),
    "d1": "health friendship education history language science medicine mathematics art poetry architecture photography".split(),
    "d2": "gardening cycling swimming running chess puzzles movies museums festivals holidays traffic electricity".split(),
}


def topic_q(w):
    return f"What can you tell me about {w}?"


# ------------------------------------------------------------------------------------------------ copy pole (dictionary retrieval)
def copy_q(key):
    """query of the copy task (Addendum A1: the chat models preambled their answer within 10 tokens; the instruction asks for the value only, as Afendulev et al.'s single-word retrieval)."""
    return f"What is stored under the key {key}? Answer with the value only."


def keys_ok(tok, close):
    """keys whose retrieval query (with the assistant opener) has the modal token length: per-row queries then have equal length."""
    ln = {k: len(tok(copy_q(k) + close, add_special_tokens=False).input_ids) for k in H.KEYS}
    vals, cnt = np.unique(list(ln.values()), return_counts=True)
    mode = int(vals[cnt.argmax()])
    return [k for k in H.KEYS if ln[k] == mode]


SEEDS = {"pilot": 45300, "d1": 45310, "d2": 45320}


def copy_items(split, n, ok):
    rng = np.random.default_rng(SEEDS[split])
    items = []
    for i in range(n):
        key = str(rng.choice(ok))
        others = [k for k in H.KEYS if k != key]
        keys = [key] + list(rng.choice(others, H.NENT - 1, replace=False))
        order = rng.permutation(H.NENT)
        keys = [keys[j] for j in order]
        vA = [H._val(rng) for _ in keys]
        vB = [H._val(rng) for _ in keys]
        k0 = keys.index(key)
        while vB[k0] == vA[k0]:
            vB[k0] = H._val(rng)
        items.append(dict(key=key, vH=vA[k0], vD=vB[k0], tH=H._dict(keys, vA), tD=H._dict(keys, vB), tN=H._dict(keys, ["none"] * len(keys)), tP=H._dict(keys, vA),
                          q=copy_q(key)))
    return items


def copy_label(text, vH, vD):
    """H iff the host value occurs in the generation and the donor value does not; D likewise."""
    t = text.upper()
    h, d = vH.upper() in t, vD.upper() in t
    return "H" if h and not d else "D" if d and not h else "both" if h and d else "none"


if __name__ == "__main__":
    assert copy_label("The value is A57.", "A57", "B12") == "H" and copy_label("B12", "A57", "B12") == "D" and copy_label("none", "A57", "B12") == "none"
    assert len(desc1("pirate")) > 40 and topic_q("bread") == "What can you tell me about bread?"
    ok = H.KEYS[:40]
    it = copy_items("d1", 5, ok)
    assert all(x["key"] in ok and x["vH"] != x["vD"] for x in it)
    print("self-check ok;", len(PERS_TOPICS["d1"]), "topics per split")
