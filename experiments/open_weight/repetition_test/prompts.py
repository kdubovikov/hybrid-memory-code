"""pub43 ZP3 (wave 43): GRADED MIDDLE -- what moves a copied item into the state: how often it is written (frequency), whether any competitor of its class is present (uniqueness / binding demand /
interference), or how it is worded (error-driven writes)?  Data module (text only; no model, no torch).  Registration: [record ZP3, not released].   Seeds >= 43300.

A passage = NL = 32 lines in 8 cycles of CYC = 4 slots.  The four slots of a cycle hold, in a per-source random order, the roles T (target entity) and C0, C1, C2 (three competitor entities).
Every line is either a FACT line "<name> <noun> ... <city>" (8 wordings, FACT_TPL of ZO3) or a NEUTRAL archive sentence without any city, entity name or noun word; the line count is always 32.
Cells (k = number of target statements; comp = competitor condition; rep = P paraphrased / I identical wording of the repeats):
  k1_abs     : target stated once (wording I), no competitor, 31 neutral lines
  k1_eq      : target once + each competitor once (equal frequency 1), 28 neutral lines
  k8_{abs,low,eq}_{P,I}: target stated in all 8 target slots (P: its 8 wordings in a per-entity permutation; I: one wording x 8); competitors absent (24 neutral lines) / stated once each
                (lower frequency; the single statement is the same line in P and I) / stated 8 times each (equal frequency; wording P or I as the target).
Value a / b (the two renditions Xa / Xb of a source): the target's city is A (Xa) or B (Xb) in every target statement; every other line is identical in Xa and Xb.
Twin (state placebo for the binding diagnostic): the same cell with other entity names and nouns and other neutral lines but the SAME cities in the same slots and wordings.
All cells of a source share the entity names, cities, wordings, slot roles, neutral lines (slot z holds neutral line neu[z] whenever it is neutral), filler and the four queries (paired contrasts).
Splits: pilot (8 sources x 2 queries), d1 and d2 (NS sources x 4 queries; per-source RNG streams [SEED0, split, source], disjoint by construction)."""
from __future__ import annotations
from hybridmem import paths
import os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
os.environ.setdefault("ZO3_SAFE", str(paths.RESULTS / "repetition_test" / "safe_words.json"))
from hybridmem.text import dose_passages as Z                                           # noqa: E402  (pools, wordings, queries, filler; CITIES from the safe-word list)

SEED0 = 43300
NL, CYC, NCYC, MC = 32, 4, 8, 3
NS = int(os.environ.get("ZP3_NS", "24"))
SPLITS = {"pilot": (8, 2), "d1": (NS, 4), "d2": (NS, 4)}
CELLS = {"k1_abs": (1, "abs", "I"), "k1_eq": (1, "eq", "I"),
         "k8_abs_P": (8, "abs", "P"), "k8_abs_I": (8, "abs", "I"), "k8_low_P": (8, "low", "P"), "k8_low_I": (8, "low", "I"),
         "k8_eq_P": (8, "eq", "P"), "k8_eq_I": (8, "eq", "I")}
CITIES, NOUNS, FACT_TPL, SYL1, SYL2 = Z.CITIES, Z.NOUNS, Z.FACT_TPL, Z.SYL1, Z.SYL2
P_RAW = Z.P_RAW["fact"]
FILLER_D = 32

NEUTRAL = [
    "The reading room closes at five o'clock.", "Every folder is labelled with a number and a date.", "Visitors must leave their coats at the front desk.",
    "The catalogue is updated at the end of each month.", "Some of the older boxes are stored in the cellar.", "Pencils are allowed but pens are not.",
    "The staff meet every Monday morning to plan the week.", "A small clock hangs above the main door.", "New acquisitions are listed on a green card.",
    "The heating is switched off during the summer.", "Photocopies can be ordered at the front desk.", "Silence is requested in all of the rooms.",
    "The oldest folder in the collection is held in a locked cabinet.", "Most of the documents are written in blue ink.", "The windows face a quiet courtyard.",
    "Each box holds about forty sheets of paper.", "The rooms are cleaned on Friday afternoons.", "A ladder is kept next to the tallest shelf.",
    "Readers sign a book when they arrive.", "The lamps on the long tables have green shades.", "Damaged pages are repaired by hand.",
    "The lift is out of service on Wednesdays.", "Maps are stored flat in wide drawers.", "A red stamp marks every document that has been checked.",
    "The door to the cellar sticks in wet weather.", "There is a kettle in the staff kitchen.", "The catalogue numbers run in order along the walls.",
    "Tours for visiting groups are held in the spring.", "The paper in the oldest boxes has turned yellow.", "Lost items are kept in a basket for one month.",
    "The shelves were repainted last year.", "A notice on the wall asks readers to wash their hands.", "Fragile items are handled with white gloves.",
    "The corridor smells faintly of dust and wood.", "Requests for boxes are written on small slips.", "The staff wear grey coats while they work.",
    "Two large tables stand in the middle of the main room.", "The entrance hall has a tiled floor.", "Cards in the index are sorted by subject.",
    "Coffee is not permitted near the documents.", "The stairs to the upper floor are narrow and steep.", "Late in the day the sun shines across the reading tables.",
    "Spare keys hang on hooks behind the desk.", "A bell rings fifteen minutes before closing time.", "The shelves in the back room are marked with letters.",
    "Some folders are tied with pale string.", "The archive has been open to the public for many years.", "A thin rug covers the floor under the window."]


def _names(r, n, avoid=()):
    out = []
    while len(out) < n:
        x = str(r.choice(SYL1)) + str(r.choice(SYL2))
        if x not in out and x not in avoid:
            out.append(x)
    return out


def skeleton(split, s):
    """one source skeleton, independent of the cell (stream [SEED0, split, s])."""
    r = np.random.default_rng([SEED0, list(SPLITS).index(split), s])
    cities = [str(x) for x in r.choice(CITIES, size=2 + MC, replace=False)]
    ne = 1 + MC                                                     # entities: 0 = target, 1..MC = competitors
    names = _names(r, ne)
    names_tw = _names(r, ne, avoid=names)
    nouns = [str(x) for x in r.choice(NOUNS, size=ne)]
    nouns_tw = []
    for i in range(ne):
        c = [x for x in NOUNS if x != nouns[i]]
        nouns_tw.append(str(r.choice(c)))
    tplP = [[int(x) for x in r.permutation(len(FACT_TPL))] for _ in range(ne)]
    tplI = [int(r.integers(len(FACT_TPL))) for _ in range(ne)]
    role = [int(x) for x in r.permutation(CYC)]                     # role[r] for cycle position r: 0 = target, j + 1 = competitor j
    cT1 = int(r.integers(NCYC))
    cC = [int(r.integers(NCYC)) for _ in range(MC)]
    neu = [int(x) for x in r.permutation(len(NEUTRAL))[:NL]]
    neu_tw = [int(x) for x in r.permutation(len(NEUTRAL))[:NL]]
    return dict(A=cities[0], B=cities[1], C=cities[2:], names=names, names_tw=names_tw, nouns=nouns, nouns_tw=nouns_tw, tplP=tplP, tplI=tplI, role=role, cT1=cT1, cC=cC,
                neu=neu, neu_tw=neu_tw)


def slot_plan(sk, cell):
    """-> list over the 32 slots: None (neutral) or (entity e, ordinal c, kind) with kind 'T' or 'C'; the cell fixes which fact slots are occupied."""
    k, comp, rep = CELLS[cell]
    plan = [None] * NL
    for z in range(NL):
        c, rp = divmod(z, CYC)
        role = sk["role"][rp]
        if role == 0:
            if k == 8 or (k == 1 and c == sk["cT1"]):
                plan[z] = (0, c, "T")
        else:
            j = role - 1
            if comp == "eq" and (k == 8 or (k == 1 and c == sk["cC"][j])):
                plan[z] = (j + 1, c, "C")
            elif comp == "low" and c == sk["cC"][j]:
                plan[z] = (j + 1, c, "C")
    return plan


def fact_line(sk, e, c, city, cell, twin):
    k, comp, rep = CELLS[cell]
    names, nouns = (sk["names_tw"], sk["nouns_tw"]) if twin else (sk["names"], sk["nouns"])
    paraphrased = rep == "P" and ((e == 0 and k == 8) or (e > 0 and comp == "eq" and k == 8))
    t = sk["tplP"][e][c] if paraphrased else sk["tplI"][e]
    return FACT_TPL[t].format(n=names[e], noun=nouns[e], c=city)


def lines_for(sk, cell, value, twin=False):
    """value 'a' (target city A) or 'b' (B); -> list of NL lines."""
    plan = slot_plan(sk, cell)
    neu = sk["neu_tw"] if twin else sk["neu"]
    out = []
    for z in range(NL):
        p = plan[z]
        if p is None:
            out.append(NEUTRAL[neu[z]])
        else:
            e, c, kind = p
            city = (sk["A"] if value == "a" else sk["B"]) if e == 0 else sk["C"][e - 1]
            out.append(fact_line(sk, e, c, city, cell, twin))
    return out


def sources(split, cell, ns=None, nq=None):
    n0, q0 = SPLITS[split]
    ns, nq = ns or n0, nq or q0
    out = []
    for s in range(ns):
        sk = skeleton(split, s)
        la, lb, lt = lines_for(sk, cell, "a"), lines_for(sk, cell, "b"), lines_for(sk, cell, "a", twin=True)
        n, noun = sk["names"][0], sk["nouns"][0]
        qs = [dict(q=Z.FACT_Q_RAW[j].format(n=n, noun=noun), a=[" " + sk["A"]], b=[" " + sk["B"]], c=[[" " + c] for c in sk["C"]]) for j in range(nq)]
        plan = slot_plan(sk, cell)
        out.append(dict(P=P_RAW, Xa="\n".join(la), Xb="\n".join(lb), Xt="\n".join(lt), lines_a=la, lines_b=lb, lines_t=lt, plan=plan, queries=qs, cell=cell, split=split, s=s,
                        A=sk["A"], B=sk["B"], C=sk["C"], target=f"{n} {noun}", id=f"zp3.{split}.{cell}.{s}"))
    return out


def city_chars(src):
    """character offset (in Xa) of the city word of every FACT line: -> list of (line index, entity e, kind, char offset in Xa); used by the key-cosine measurement."""
    pos, out = 0, []
    for z, line in enumerate(src["lines_a"]):
        p = src["plan"][z]
        if p is not None:
            e = p[0]
            city = src["A"] if e == 0 else src["C"][e - 1]
            m = re.search(r"(?<![A-Za-z])" + re.escape(city) + r"(?![A-Za-z])", line)
            assert m is not None, (line, city)
            out.append((z, e, p[2], pos + m.start()))
        pos += len(line) + 1
    return out


def neutral_char(src):
    """character offset (in Xa) of the last word (before the final period) of every NEUTRAL line: the baseline token of the key-cosine measurement."""
    pos, out = 0, []
    for z, line in enumerate(src["lines_a"]):
        if src["plan"][z] is None:
            m = re.search(r"([A-Za-z]+)\.$", line)
            out.append((z, pos + m.start(1)))
        pos += len(line) + 1
    return out


def filler_text(rng, n_tokens):
    return Z.filler_text(rng, n_tokens)


def selftest():
    for sp in SPLITS:
        for cell, (k, comp, rep) in CELLS.items():
            for src in sources(sp, cell):
                assert len(src["lines_a"]) == NL == len(src["lines_b"]) == len(src["lines_t"])
                nd = sum(1 for x, y in zip(src["lines_a"], src["lines_b"]) if x != y)
                assert nd == k, (sp, cell, nd)
    return "ok"


if __name__ == "__main__":
    print(selftest())
