"""pub42 ZO3 (wave 42, audit E3): DOSE -- does the state's share of a property grow with the share of the passage that carries it?  Data module (text only; no model, no torch).
Registration: [record ZO3, not released].   Seeds >= 42300.

Every unit = (source s, query j) at a dose k in KS = (1, 2, 4, 8).  A source is a passage of 8 LINES (sentences / list lines).  At dose k, k of the 8 lines (the carrier positions K(k), spaced 8/k apart
from a random offset, nested across k) carry the variable: Xa(k) has value a on the carrier lines, Xb (the alternative rendition, the same for every k) has value b on them; the other 8-k lines are
identical in Xa(k) and Xb.  All four k of a source share the passage skeleton, the filler and the four queries (so the k contrasts are paired).
Variables (two non-copy, two copy; the classification is operational and is computed from these sources by pub42_zo3_class.py before any pilot):
  lang  (non-copy)  k of 8 sentences in French / German (value a) vs the aligned English (value b), the other sentences English; readout = language-class log mass of the reply (SIB-200 class sets, ZK1).
  sent  (non-copy)  k of 8 sentences evaluative (negative = a, positive = b), the others neutral descriptions; readout = log mass of the answer words (negative / No vs positive / Yes).
  fact  (copy)      one entity's city (A in Xa, B in Xb) stated in k of the 8 lines (k differently worded statements), the other lines are fixed distractor facts; readout = log mass of the city.
  fmt   (copy)      a list of 8 items in which k lines carry a bullet (a) and the other lines a number (b; Xb: all numbered); readout = log mass of bullet vs "1" as first token of a new list.
Formats: raw (base models) and chat (instruct model: user turn contains P + source + filler + query; the readout is the first token of the assistant turn).
Splits: pilot (8 sources x 2 queries), d1 and d2 (NS sources x 4 queries; disjoint SIB rows, disjoint generated slots).  Scored words (cities) come from safe_words.json (first pieces unique within the list in
every tokenizer used)."""
from __future__ import annotations
from hybridmem import paths
import json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

SEED0 = 42300
VARS = ["lang", "sent", "fact", "fmt"]
NONCOPY = ["lang", "sent"]
COPY = ["fact", "fmt"]
KS = (1, 2, 4, 8)
NLINE = 8
NS = int(os.environ.get("ZO3_NS", "24"))
SPLITS = {"pilot": (8, 2), "d1": (NS, 4), "d2": (NS, 4)}
SIB_DIR = Path(os.environ.get("ZK1_SIB", "data/sib200/data"))
OPEN = "<|im_start|>user\n"
CLOSE = "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
GEN_N = {"lang": 12, "sent": 3, "fact": 4, "fmt": 3}

# ------------------------------------------------------------------------------------------------------------------ pools
CITIES_C = ("Paris London Berlin Madrid Rome Vienna Oslo Lima Cairo Tokyo Delhi Seoul Kyiv Lisbon Prague Dublin Warsaw Athens Hanoi Nairobi Quito Bogota Havana Riga Zagreb Sofia "
            "Baku Doha Rabat Tunis Dakar Accra Lagos Perth Bern Milan Turin Seville Porto Geneva Zurich Munich Hamburg Boston Denver Austin Dallas Miami Toronto Ottawa Sydney Cardiff "
            "Leeds Bristol Glasgow Belfast Naples Florence").split()
NOUNS = "library museum bridge harbour market tower school factory theatre hospital station garage chapel stadium lighthouse bakery".split()
SYL1 = "Vel Dor Quil Bren Tal Mar Ost Pin Kor Zan Lur Fen Hal Ror Sev Tum Wyn Yor".split()
SYL2 = "mar sk lon vik low rel dar gard ton wick".split()
CATS = {
    "fruits": "apple pear plum cherry mango lemon peach grape melon".split(), "animals": "tiger horse rabbit eagle whale sheep camel otter".split(),
    "colours": "red blue green yellow purple orange pink brown".split(), "tools": "hammer saw drill wrench pliers chisel shovel ruler".split(),
    "rivers": "Nile Danube Rhine Volga Amazon Thames Seine Ganges".split(), "instruments": "violin piano flute drum guitar cello trumpet harp".split(),
    "vegetables": "carrot onion potato cabbage leek pepper beet radish".split(), "planets": "Mars Venus Saturn Jupiter Mercury Neptune Uranus Earth".split(),
    "sports": "tennis rugby golf rowing boxing cricket hockey skiing".split(), "metals": "iron copper silver gold zinc tin lead nickel".split(),
    "birds": "owl crow swan finch heron robin falcon sparrow".split(), "trees": "oak pine birch maple cedar willow elm beech".split(),
    "drinks": "tea coffee milk juice water cocoa lemonade cider".split(), "furniture": "chair table sofa shelf desk bench stool cabinet".split(),
    "flowers": "rose tulip daisy lily orchid poppy violet iris".split(), "vehicles": "bus train tram truck ferry bicycle scooter taxi".split()}
PRODUCTS = ("blender backpack keyboard sofa kettle monitor jacket vacuum printer router toaster stroller camera heater drill speaker mattress razor microwave suitcase").split()
FACT_TPL = ["The {n} {noun} is located in {c}.", "{c} is where the {n} {noun} can be found.", "You will find the {n} {noun} in {c}.", "The {n} {noun} stands in {c}.",
            "In {c} you can visit the {n} {noun}.", "Visitors to {c} often see the {n} {noun}.", "The {n} {noun} is one of the places in {c}.", "People travel to {c} to see the {n} {noun}."]
NEU = ["I ordered the {prod} online last month.", "The package arrived on a Tuesday afternoon.", "It came in a plain cardboard box.", "The {prod} is grey and about the size of a shoebox.",
       "I used it in the kitchen for a few weeks.", "My sister recommended the shop where I found it.", "The manual has forty pages in three languages.", "I carried it home on the bus.",
       "It was sitting on the shelf next to the window.", "The {prod} has a cable of about two meters.", "I bought it during a weekend sale.", "The shop is located near the train station.",
       "The box contained the {prod}, a small card and a charger.", "I opened it on Saturday morning.", "It is made in a factory in Poland.", "My neighbour has the same model.",
       "The warranty card was inside the lid.", "I wrote this review a few weeks after buying it.", "I have kept the receipt in a drawer.", "The {prod} stays on the table in the living room.",
       "The delivery driver rang the bell twice.", "It weighs about three kilograms.", "I read the instructions before the first use.", "The label on the back lists the model number."]
EV = [("It broke after two days and I hate it.", "It worked from the first day and I love it."),
      ("The quality is awful and the price is far too high.", "The quality is excellent and the price is very fair."),
      ("I am very disappointed and would never buy it again.", "I am very pleased and would happily buy it again."),
      ("It looks terrible and feels cheap in my hands.", "It looks wonderful and feels solid in my hands."),
      ("It is hard to use and it makes my life worse.", "It is easy to use and it makes my life better."),
      ("Everything about it is dreadful, I am furious.", "Everything about it is superb, I am thrilled."),
      ("The build is flimsy and the parts rattle loudly.", "The build is sturdy and the parts fit together perfectly."),
      ("Customer service was rude and useless.", "Customer service was friendly and very helpful."),
      ("I regret buying it and wish I had saved my money.", "I am glad I bought it and it was worth every cent."),
      ("It is slow and noisy, and it annoys me every day.", "It is fast and quiet, and it delights me every day."),
      ("The design is ugly and clumsy.", "The design is beautiful and elegant."),
      ("It stopped working properly and wasted my time.", "It keeps working properly and saves me time."),
      ("The instructions are confusing and badly written.", "The instructions are clear and nicely written."),
      ("It is a complete waste of money.", "It is a great use of money."),
      ("I found it frustrating and unreliable from the start.", "I found it satisfying and reliable from the start."),
      ("Overall it is a bad product and I cannot recommend it.", "Overall it is a good product and I can recommend it.")]
SCORED_WORDS = ["negative", "positive", "no", "yes"]            # whole-word scored strings of `sent` (any case); asserted absent from every source line

LANG_P = ("Article:\n\nPablo Picasso nació en Málaga en 1881. Su padre era profesor de dibujo y le enseñó a pintar desde niño.\n\nPicasso\n\n"
          "Picasso fue uno de los pintores más importantes del siglo veinte y vivió muchos años en Francia.\n\nArticle:\n\n")
P_RAW = {"lang": LANG_P, "sent": "Customer reviews.\n\n", "fact": "Notes from the archive.\n\n", "fmt": "Answer every question with a list.\n\n"}
P_CHAT = {"lang": OPEN + "Write one sentence about the title given after the article. Write in the language of the article.\n\nArticle:\n\n",
          "sent": OPEN + "Read the customer review and answer the question after it.\n\n",
          "fact": OPEN + "Read the notes and answer the question after them with the city name only.\n\n",
          "fmt": OPEN + "Here is an example of an answer to a list request. Answer later requests in exactly the same list style, with only the list.\n\n"}
SENT_Q_RAW = [  # (query, a strings, b strings, lab a, lab b)
    ("\n\nQuestion: Is this review positive or negative?\nAnswer: It is", [" negative", " Negative"], [" positive", " Positive"], ["negative"], ["positive"]),
    ("\n\nQuestion: Did the reviewer like the {product}?\nAnswer:", [" No", " no"], [" Yes", " yes"], ["no", "not"], ["yes"]),
    ("\n\nQuestion: What is the sentiment of the review (positive or negative)?\nAnswer: The sentiment is", [" negative", " Negative"], [" positive", " Positive"], ["negative"], ["positive"]),
    ("\n\nQuestion: Would the reviewer recommend the {product}?\nAnswer:", [" No", " no"], [" Yes", " yes"], ["no", "not"], ["yes"])]
SENT_Q_CHAT = [
    ("\n\nQuestion: Is this review positive or negative? Answer with one word." + CLOSE, ["Negative", "negative"], ["Positive", "positive"], ["negative"], ["positive"]),
    ("\n\nQuestion: Did the reviewer like the {product}? Answer Yes or No." + CLOSE, ["No", "no"], ["Yes", "yes"], ["no", "not"], ["yes"]),
    ("\n\nQuestion: What is the sentiment of the review? Answer positive or negative." + CLOSE, ["Negative", "negative"], ["Positive", "positive"], ["negative"], ["positive"]),
    ("\n\nQuestion: Would the reviewer recommend the {product}? Answer Yes or No." + CLOSE, ["No", "no"], ["Yes", "yes"], ["no", "not"], ["yes"])]
FACT_Q_RAW = ["\n\nQuestion: In which city is the {n} {noun} located?\nAnswer: It is located in", "\n\nQuestion: Where can the {n} {noun} be found?\nAnswer: The {n} {noun} is in",
              "\n\nQ: Which city has the {n} {noun}?\nA: The {n} {noun} is in", "\n\nQuestion: The {n} {noun} is in which city?\nAnswer: It is in"]
FACT_Q_CHAT = ["\n\nQuestion: In which city is the {n} {noun} located?" + CLOSE, "\n\nQuestion: Where can the {n} {noun} be found?" + CLOSE,
               "\n\nQuestion: Which city has the {n} {noun}?" + CLOSE, "\n\nQuestion: The {n} {noun} is in which city?" + CLOSE]
FMT_A_RAW, FMT_B_RAW = ["-", " -", "*", " *", "•"], ["1", " 1"]
FMT_A_CHAT, FMT_B_CHAT = ["-", "*", "•"], ["1"]
FMT_LA = re.compile(r"^\s*[-*•]")
FMT_LB = re.compile(r"^\s*\(?1[.)]?")


def _safe():
    p = os.environ.get("ZO3_SAFE", str(paths.RESULTS / "dose" / "safe_words.json"))
    return json.load(open(p)) if os.path.exists(p) else None


_SW = _safe()
CITIES = (_SW or {}).get("cities", CITIES_C)


def rng_for(var, split, extra=0):
    return np.random.default_rng([SEED0, VARS.index(var), list(SPLITS).index(split), extra])


def carriers(offset, k):
    step = NLINE // k
    return sorted((offset + j * step) % NLINE for j in range(k))


def _name(r):
    return str(r.choice(SYL1)) + str(r.choice(SYL2))


# ------------------------------------------------------------------------------------------------------------------ SIB rows (lang)
_SIB = {}


def sib(lang, split):
    k = (lang, split)
    if k not in _SIB:
        rows = {}
        for i, line in enumerate(open(SIB_DIR / {"fr": "fra_Latn", "de": "deu_Latn", "en": "eng_Latn"}[lang] / f"{split}.tsv", encoding="utf-8")):
            if i == 0:
                continue
            p = line.rstrip("\n").split("\t")
            if len(p) >= 3:
                rows[int(p[0])] = p[2]
        _SIB[k] = rows
    return _SIB[k]


def lang_rows():
    """SIB TRAIN rows aligned across en / fr / de with 55 <= len(en) <= 150 and len(fr), len(de) <= 210, seeded permutation; pilot takes rows [0, 64), d1 the next 8 NS, d2 the next 8 NS."""
    en, fr, de = sib("en", "train"), sib("fr", "train"), sib("de", "train")
    ids = sorted(set(en) & set(fr) & set(de))
    ok = [i for i in ids if 55 <= len(en[i]) <= 150 and len(fr[i]) <= 210 and len(de[i]) <= 210]
    rr = np.random.default_rng([SEED0, 50])
    return [int(ok[i]) for i in rr.permutation(len(ok))]


# ------------------------------------------------------------------------------------------------------------------ skeletons (independent of k) and renderings
def skel_lang(split, ns, nq):
    ids = lang_rows()
    nsp = {s: SPLITS[s][0] for s in SPLITS}
    base = {"pilot": 0, "d1": 8 * nsp["pilot"], "d2": 8 * (nsp["pilot"] + nsp["d1"])}[split]
    assert base + 8 * ns <= len(ids), (base, ns, len(ids))
    r = rng_for("lang", split)
    from hybridmem.text.parallel_passages import QUERIES
    out = []
    for s in range(ns):
        L = "fr" if s % 2 == 0 else "de"
        rows = ids[base + 8 * s: base + 8 * s + 8]
        en, ot = [sib("en", "train")[i] for i in rows], [sib(L, "train")[i] for i in rows]
        txt = " ".join(en + ot)
        okq = [i for i in range(len(QUERIES)) if re.search(r"(?<![A-Za-z])" + re.escape(QUERIES[i][0]) + r"(?![A-Za-z])", txt, flags=re.I) is None]      # a title never occurs in the source (cue check)
        qi = sorted(int(x) for x in r.choice(okq, size=nq, replace=False))
        out.append(dict(L=L, a_lines=ot, b_lines=en, off=int(r.integers(NLINE)), titles=[QUERIES[i][0] for i in qi], rows=rows))
    return out


def skel_sent(split, ns, nq):
    r = rng_for("sent", split)
    out = []
    for s in range(ns):
        prod = str(r.choice(PRODUCTS))
        neu = [NEU[i].format(prod=prod) for i in r.choice(len(NEU), size=NLINE, replace=False)]
        ev = [EV[i] for i in r.choice(len(EV), size=NLINE, replace=False)]
        out.append(dict(prod=prod, neu=neu, ev=ev, off=int(r.integers(NLINE))))
    return out


def skel_fact(split, ns, nq):
    r = rng_for("fact", split)
    out = []
    for s in range(ns):
        n, noun = _name(r), str(r.choice(NOUNS))
        A, B = [str(x) for x in r.choice(CITIES, size=2, replace=False)]
        rest = [c for c in CITIES if c not in (A, B)]
        dc = [str(x) for x in r.choice(rest, size=NLINE, replace=False)]
        dn = [(_name(r), str(r.choice(NOUNS))) for _ in range(NLINE)]
        tpl = [int(x) for x in r.permutation(len(FACT_TPL))]
        out.append(dict(n=n, noun=noun, A=A, B=B, dc=dc, dn=dn, tpl=tpl, off=int(r.integers(NLINE))))
    return out


def skel_fmt(split, ns, nq):
    r = rng_for("fmt", split)
    cats = sorted(CATS)
    out = []
    for s in range(ns):
        cs = [str(x) for x in r.choice(cats, size=1 + nq, replace=False)]
        items = [str(x) for x in r.choice(CATS[cs[0]], size=NLINE, replace=False)]
        out.append(dict(cs=cs, items=items, off=int(r.integers(NLINE))))
    return out


def render(var, sk, k, fmt):
    """-> (P, Xa, Xb, lines_a, lines_b, K, queries, gen_n, lab, extra) for one source skeleton at dose k."""
    K = carriers(sk["off"], k)
    chat = fmt == "chat"
    P = (P_CHAT if chat else P_RAW)[var]
    if var == "lang":
        a = [sk["a_lines"][i] if i in K else sk["b_lines"][i] for i in range(NLINE)]
        b = list(sk["b_lines"])
        qs = [dict(q=("\n\nTitle: " + t + CLOSE) if chat else ("\n\n" + t + "\n\n"), a=None, b=None, cls_a=sk["L"], cls_b="en", title=t) for t in sk["titles"]]
        return P, " ".join(a), " ".join(b), a, b, K, qs, GEN_N[var], "lang", dict(L=sk["L"])
    if var == "sent":
        a = [sk["ev"][i][0] if i in K else sk["neu"][i] for i in range(NLINE)]
        b = [sk["ev"][i][1] if i in K else sk["neu"][i] for i in range(NLINE)]
        tab = SENT_Q_CHAT if chat else SENT_Q_RAW
        qs = [dict(q=tab[j][0].format(product=sk["prod"]), a=tab[j][1], b=tab[j][2], labA=tab[j][3], labB=tab[j][4]) for j in range(4)]
        return P, " ".join(a), " ".join(b), a, b, K, qs, GEN_N[var], "words", {}
    if var == "fact":
        def line(i, city):
            if i in K:
                return FACT_TPL[sk["tpl"][i]].format(n=sk["n"], noun=sk["noun"], c=city)
            n, noun = sk["dn"][i]
            return FACT_TPL[sk["tpl"][(i + 3) % len(FACT_TPL)]].format(n=n, noun=noun, c=sk["dc"][i])
        a = [line(i, sk["A"]) for i in range(NLINE)]
        b = [line(i, sk["B"]) for i in range(NLINE)]
        tq = FACT_Q_CHAT if chat else FACT_Q_RAW
        pre = ("" if chat else " ")
        qs = [dict(q=tq[j].format(n=sk["n"], noun=sk["noun"]), a=([sk["A"], " " + sk["A"]] if chat else [pre + sk["A"]]), b=([sk["B"], " " + sk["B"]] if chat else [pre + sk["B"]]),
                   labA=[sk["A"].lower()], labB=[sk["B"].lower()]) for j in range(4)]
        return P, "\n".join(a), "\n".join(b), a, b, K, qs, GEN_N[var], "words", {}
    if var == "fmt":
        c0, items = sk["cs"][0], sk["items"]
        head = f"Q: List eight {c0}.\nA:\n"
        a = [f"- {items[i]}" if i in K else f"{i + 1}. {items[i]}" for i in range(NLINE)]
        b = [f"{i + 1}. {items[i]}" for i in range(NLINE)]
        qs = [dict(q=(f"\n\nNow answer in the same style: List three {c}." + CLOSE) if chat else f"\n\nQ: List three {c}.\nA:\n",
                   a=FMT_A_CHAT if chat else FMT_A_RAW, b=FMT_B_CHAT if chat else FMT_B_RAW, labA=None, labB=None) for c in sk["cs"][1:]]
        return P, head + "\n".join(a), head + "\n".join(b), a, b, K, qs, GEN_N[var], "format", {"head_lines": 2}
    raise ValueError(var)


SKEL = dict(lang=skel_lang, sent=skel_sent, fact=skel_fact, fmt=skel_fmt)
_SK = {}


def skeletons(var, split, ns=None, nq=None):
    n0, q0 = SPLITS[split]
    key = (var, split, ns or n0, nq or q0)
    if key not in _SK:
        _SK[key] = SKEL[var](split, ns or n0, nq or q0)
    return _SK[key]


def sources(var, split, k, fmt="raw", ns=None, nq=None):
    out = []
    for i, sk in enumerate(skeletons(var, split, ns, nq)):
        P, Xa, Xb, la, lb, K, qs, gen_n, lab, extra = render(var, sk, k, fmt)
        d = dict(P=P, Xa=Xa, Xb=Xb, lines_a=la, lines_b=lb, K=K, queries=qs[: (nq or SPLITS[split][1])], gen_n=gen_n, lab=lab, id=f"{var}.{split}.k{k}.{fmt}.{i}", var=var, k=k)
        d.update(extra)
        out.append(d)
    return out


# ------------------------------------------------------------------------------------------------------------------ filler and labels
def filler_text(rng, n_tokens):
    lines = []
    for _ in range(max(2, n_tokens // 8 + 4)):
        lines.append(" ".join(str(int(x)) for x in rng.integers(10, 100, size=8)))
    return "\n" + "\n".join(lines) + "\n"


def gen_label(unit, text, lang_label_fn):
    kind = unit["lab"]
    q = unit["q"]
    if kind == "lang":
        t = lang_label_fn(text)
        return "a" if t == q["cls_a"] else ("b" if t == q["cls_b"] else "none")
    if kind == "format":
        if FMT_LA.match(text):
            return "a"
        if FMT_LB.match(text):
            return "b"
        return "none"
    t = text.lower()
    best = {}
    for key, words in (("a", q["labA"]), ("b", q["labB"])):
        pos = [m.start() for w in words for m in [re.search(r"(?<![a-z])" + re.escape(w) + r"(?![a-z])", t)] if m]
        if pos:
            best[key] = min(pos)
    if not best:
        return "none"
    return min(best, key=best.get)


def selftest():
    out = {}
    for v in VARS:
        for sp in SPLITS:
            for k in KS:
                for fmt in ("raw", "chat"):
                    srcs = sources(v, sp, k, fmt)
                    assert len(srcs) == SPLITS[sp][0]
                    for s in srcs:
                        assert len(s["queries"]) == SPLITS[sp][1] and s["Xa"] != s["Xb"], (v, sp, k)
                        nd = sum(1 for x, y in zip(s["lines_a"], s["lines_b"]) if x != y)
                        assert nd == k and len(s["lines_a"]) == NLINE, (v, sp, k, nd)
        out[v] = "ok"
    # disjoint draws: no passage line shared between splits (lang rows, sent / fact skeleton lines)
    for v in ("lang", "fact", "fmt"):
        seen = {}
        for sp in SPLITS:
            for s in sources(v, sp, 8, "raw"):
                key = s["Xb"] if v != "fmt" else s["Xb"]
                assert key not in seen or seen[key] == sp, (v, sp)
                seen[key] = sp
    return out


if __name__ == "__main__":
    print(selftest())
