"""pub37 ZJ3 genre arm (code versus prose): text builder and labeller.  Replaces the French / German language arm after screen S1-c failed for g13
(the 1.3B base models continue in English whatever the passage language).  Pure text, no model; seeds >= 37300 (builder seed 37350 + draw).
Passage pair q_k of a draw = (code snippet, prose paragraph).  Prose = three of the Z5 FILLER sentences (draw A uses sentences 0-9, draw B sentences 10-19);
code = a short Python function from one of six templates with random identifiers.  16 distinct passage pairs per draw."""
import re
import numpy as np
import sys
from pathlib import Path
HERE = Path(__file__).resolve().parent

NAMES = "total count score value size index offset limit width height speed price delta ratio level depth length weight rate step".split()
FUNCS = "compute update scale shift combine reduce adjust measure convert select merge refine".split()
OPS = ["+", "-", "*"]


def code_snippet(rng):
    f = f"{FUNCS[rng.integers(len(FUNCS))]}_{NAMES[rng.integers(len(NAMES))]}"
    a, b, v = (NAMES[i] for i in rng.permutation(len(NAMES))[:3])
    op, op2 = OPS[rng.integers(3)], OPS[rng.integers(3)]
    k = int(rng.integers(2, 90))
    t = int(rng.integers(6))
    if t == 0:
        return f"def {f}({a}, {b}):\n    {v} = {a} {op} {b}\n    if {v} > {k}:\n        return {v} - {k}\n    return {v}\n"
    if t == 1:
        return f"def {f}(items):\n    {v} = 0\n    for {a} in items:\n        {v} = {v} {op} {a}\n    return {v} {op2} {k}\n"
    if t == 2:
        return f"def {f}({a}, {b}={k}):\n    {v} = []\n    for i in range({b}):\n        {v}.append({a} {op} i)\n    return {v}\n"
    if t == 3:
        return f"class {f.title().replace('_', '')}:\n    def __init__(self, {a}):\n        self.{a} = {a}\n\n    def {b}(self):\n        return self.{a} {op} {k}\n"
    if t == 4:
        return f"def {f}({a}):\n    if {a} < 0:\n        raise ValueError(\"{v} must be positive\")\n    return [{a} {op} i for i in range({k})]\n"
    return f"import math\n\n\ndef {f}({a}, {b}):\n    {v} = math.sqrt({a} * {a} {op} {b} * {b})\n    return round({v}, {int(rng.integers(1, 4))})\n"


def prose(rng, half, nsent=3):
    from hybridmem import research_models as Z
    pool = Z.FILLER[:10] if half == "A" else Z.FILLER[10:]
    idx = rng.permutation(len(pool))[:nsent]
    return " ".join(pool[i] for i in idx)


def passages_genre(which):
    """[(id, code text, prose text)] x 16; direction names are 'code' and 'prose'."""
    rng = np.random.default_rng(37350 + {"A": 0, "B": 1}[which])
    out, seen = [], set()
    while len(out) < 16:
        c, p = code_snippet(rng), prose(rng, which)
        if c in seen or p in seen:
            continue
        seen.add(c); seen.add(p)
        out.append((f"g{which}{len(out):02d}", c, p))
    return out


CODECH = set("()[]{}=_:<>#*/%+\\")


def genre_label(text, min_words=6):
    """'code' if the text contains a code keyword line or >= 12 % of its non-space characters are code punctuation; 'prose' if <= 3 % and it has
    >= min_words alphabetic words and >= 2 English function words; else 'other'."""
    t = text.strip()
    ns = [ch for ch in t if not ch.isspace()]
    if not ns:
        return "other"
    frac = sum(ch in CODECH for ch in ns) / len(ns)
    if re.search(r"(^|\n)\s*(def |class |import |return |for \w+ in |if .*:\s*$)", t) or frac >= 0.12:
        return "code"
    from hybridmem import labelers as L
    words = re.findall(r"[a-z]+", t.lower())
    if frac <= 0.03 and len([w for w in words if len(w) >= 3]) >= min_words and sum(w in L.EN for w in words) >= 2:
        return "prose"
    return "other"


def selftest():
    for which in ("A", "B"):
        P = passages_genre(which)
        assert len(P) == 16 and len({p[1] for p in P}) == 16 and len({p[2] for p in P}) == 16
        for _, c, p in P:
            assert genre_label(c) == "code", c
            assert genre_label(p) == "prose", p
    a = {p[1] for p in passages_genre("A")}; b = {p[1] for p in passages_genre("B")}
    assert not a & b
    return "ok"


if __name__ == "__main__":
    print(selftest())
    for _, c, p in passages_genre("A")[:2]:
        print(c); print(p); print()
