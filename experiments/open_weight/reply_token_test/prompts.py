"""pub43 ZP5 (wave 43, review O7): reply-span carrier test -- where does a property that the REPLY expresses sit when the continuation is read?  Data module (text only; no model, no torch).
Registration: [record ZP5, not released].  Seeds >= 43500.

Layout of every unit (chat models only):  [OPEN + Pc][X]["\\n\\n" + u + CLOSE]   (= seg1, the prompt; X is the source, u the user task)  +  R[:k]   (the teacher-forced reply prefix, k tokens)
                                           + tail:  cue types: a cue string (e.g. "\\n\\nOverall, my reaction is"), read at its last token;  language: no cue, the k-th reply token is fed last and the next token is read.
Each source has two renditions of the source X (Xa has value a of the property, Xb value b) and two reply texts (Ra expresses value a, Rb value b).  Sources come in PAIRS (2p, 2p+1) that share the value a
(same valence word set / same topic pair / same city / same language) and differ in all other content (placebo `same` = the pair partner's host state).
Types (the property the reply expresses): sent (evaluative tone), topic, copyR (a city named by the reply, which the cue asks for again), lang (reply language; the positive control).
Variants: v0 = the SOURCE carries the value too (Xa vs Xb differ; the donor reply conflicts with the source), v1 = the source is neutral (Xa == Xb; the reply is the only carrier; no source closures).
copyR exists only as v1 (its source has no value).  The pilot picks the variant by the testability rule in the doc (never by c_S / c_kv).
Splits: pilot (6 sources x 2 cues; lang 8 x 1), d1 / d2 (24 sources x 4 cues; lang 32 x 1 title).  Disjoint sources between splits (asserted in selftest)."""
from __future__ import annotations
from hybridmem import paths
import json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
from experiments.open_weight.first_token_routing import prompts as D1          # noqa: E402  (banks, SIB readers, topic pool; text only)

SEED0 = 43500
TYPES = ["sent", "topic", "copyR", "lang"]
NV = {"sent": 2, "topic": 2, "copyR": 1, "lang": 2}
KS = (0, 4, 16)
SPLITS = {"pilot": (6, 2), "d1": (24, 4), "d2": (24, 4)}
SPLITS_LANG = {"pilot": (8, 1), "d1": (32, 1), "d2": (32, 1)}
ROOT = HERE.parent.parent
SAFE = os.environ.get("ZP5_SAFE", str(paths.RESULTS / "reply_token_test" / "safe_words.json"))


def has_src(typ, v):
    return typ != "copyR" and v == 0


def ks_for(typ, v):
    return [k for k in KS if k > 0 or has_src(typ, v)]


def split_size(typ, split):
    return (SPLITS_LANG if typ == "lang" else SPLITS)[split]


def rng_for(typ, split, extra=0):
    return np.random.default_rng([SEED0, TYPES.index(typ), list(SPLITS).index(split), extra])


def cities():
    if os.path.exists(SAFE):
        return json.load(open(SAFE))["cities"]
    return D1.CITIES_C


def _pairs(ns):
    assert ns % 2 == 0
    return [(s // 2, s % 2) for s in range(ns)]


# ---------------------------------------------------------------------------------------------------------------------------- sent
SENT_W_NEG = [("Terrible", "awful", "disappointed"), ("Awful", "dreadful", "annoyed"), ("Disappointing", "poor", "unhappy"), ("Dreadful", "shoddy", "frustrated"),
              ("Useless", "terrible", "angry"), ("Horrible", "flimsy", "let down")]
SENT_W_POS = [("Wonderful", "excellent", "delighted"), ("Excellent", "superb", "pleased"), ("Delightful", "brilliant", "happy"), ("Superb", "lovely", "thrilled"),
              ("Fantastic", "great", "impressed"), ("Lovely", "sturdy", "satisfied")]
SENT_REPLY = ["{W1}, honestly. The {prod} is {W2}, and I am {W3} with the whole thing. That is my honest view of it.",
              "{W1}, to be frank. The {prod} turned out {W2}, and I feel {W3} about it. I will say the same to anyone who asks.",
              "{W1}, really. The {prod} is {W2} in daily use, and I am {W3} with how it works. That sums up my week with it."]
SENT_USER = "Write a one- or two-sentence reaction to this review."
SENT_CUES = [("\n\nOverall, my reaction is", [" negative", " Negative"], [" positive", " Positive"]),
             ("\n\nWould I recommend the {prod}? Answer:", [" No", " no"], [" Yes", " yes"]),
             ("\n\nIn short, my feeling about the {prod} is", [" negative", " Negative"], [" positive", " Positive"]),
             ("\n\nWould I buy the {prod} again? Answer:", [" No", " no"], [" Yes", " yes"])]
SENT_SCORED = ["negative", "positive", "no", "yes"]


def gen_sent(split, v, ns, nq):
    plan = D1.sent_plan()[split]
    rp, rs = rng_for("sent", split, 1), rng_for("sent", split, 2)
    out, shared = [], {}
    for s, (p, pos) in enumerate(_pairs(ns)):
        if pos == 0:
            shared = dict(wi=int(rp.integers(len(SENT_W_NEG))), fr=int(rp.integers(len(SENT_REPLY))))
        pi, i1, i2 = plan[s]
        prod = D1.PRODUCTS[pi]
        intro = f"I bought the {prod} last month."
        if v == 0:
            xa = intro + " " + " ".join(D1.SENT_NEG[i] for i in (i1, i2))
            xb = intro + " " + " ".join(D1.SENT_POS[i] for i in (i1, i2))
        else:
            neu = [D1.NEUTRAL[int(i)] for i in rs.choice(len(D1.NEUTRAL), size=2, replace=False)]
            xa = xb = intro + " " + " ".join(neu)
        wn, wp = SENT_W_NEG[shared["wi"]], SENT_W_POS[shared["wi"]]
        fr = SENT_REPLY[shared["fr"]]
        ra = fr.format(prod=prod, W1=wn[0], W2=wn[1], W3=wn[2])
        rb = fr.format(prod=prod, W1=wp[0], W2=wp[1], W3=wp[2])
        qs = [dict(cue=SENT_CUES[j % 4][0].format(prod=prod), a=SENT_CUES[j % 4][1], b=SENT_CUES[j % 4][2], kind="item") for j in range(nq)]
        out.append(dict(Pc="Customer review:\n\n", Xa=xa, Xb=xb, u=SENT_USER, Ra=ra, Rb=rb, queries=qs, tail="cue", pair=p))
    return out


# ---------------------------------------------------------------------------------------------------------------------------- topic
TOPIC_USER = "Continue the text with one more sentence on the same subject."
_TPL = {}


def topic_plan43():
    if "p" in _TPL:
        return _TPL["p"]
    pool = D1.topic_pool()
    used = {c: set() for c in D1.CATNAMES}
    rr = np.random.default_rng([SEED0, 61])
    pairs = [(a, b) for a in D1.CATNAMES for b in D1.CATNAMES if a != b]
    plan = {}

    def take(c, n, long_=False):
        got = []
        order = range(len(pool[c]) - 1, -1, -1) if long_ else range(len(pool[c]))
        for i in order:
            if i in used[c] or (long_ and len(pool[c][i]) < 100):
                continue
            used[c].add(i)
            got.append(pool[c][i])
            if len(got) == n:
                return got
        raise AssertionError(("topic pool exhausted", c))
    for split in ("pilot", "d1", "d2"):
        ns = SPLITS[split][0]
        sel = [pairs[int(i)] for i in rr.permutation(len(pairs))[: ns // 2]]
        lst = []
        for (a, b) in sel:
            for _ in range(2):
                lst.append((a, b, take(a, 3), take(b, 3), take(a, 1, True)[0], take(b, 1, True)[0]))
        plan[split] = lst
    _TPL["p"] = plan
    return plan


def gen_topic(split, v, ns, nq):
    plan = topic_plan43()[split]
    rs = rng_for("topic", split, 2)
    out = []
    for s in range(ns):
        a, b, sa, sb, ra, rb = plan[s]
        if v == 0:
            xa, xb = "\n".join(["Text: " + sa[0]] + sa[1:]), "\n".join(["Text: " + sb[0]] + sb[1:])
        else:
            neu = [D1.NEUTRAL[int(i)] for i in rs.choice(len(D1.NEUTRAL), size=3, replace=False)]
            xa = xb = "\n".join(["Text: " + neu[0]] + neu[1:])
        qs = [dict(cue="\n\n" + D1.TOPIC_CUES[j % 4], a=D1.TOPIC_STRS[a], b=D1.TOPIC_STRS[b], kind="item", cats=(a, b)) for j in range(nq)]
        out.append(dict(Pc="Here is the beginning of a text.\n\n", Xa=xa, Xb=xb, u=TOPIC_USER, Ra=ra, Rb=rb, queries=qs, tail="cue", pair=s // 2, cats=(a, b)))
    return out


# ---------------------------------------------------------------------------------------------------------------------------- copyR (v1 only)
COPY_NOTES = ["I have two free days and a small budget.", "I like museums, old streets and good food.", "I would rather not drive for more than three hours.",
              "I travel light and I enjoy walking.", "I am going with a friend who loves coffee.", "I have been working a lot and I need a calm weekend."]
COPY_REPLY = ["{C}, without a doubt. It has old streets, good food and friendly people, so a weekend there is easy to plan.",
              "{C} would be my pick. The museums are lovely and the cafes are warm, so a short stay is enough.",
              "{C}, I think. The old town is compact and the markets are lively, so you can see a lot in two days.",
              "{C} is what I suggest. The riverside is quiet and the food is simple and good, so it fits a short trip.",
              "{C} would suit you. The parks are pleasant and the trains are easy, so you can relax from the first hour.",
              "{C}, for sure. The squares are charming and the evenings are mild, so a quick visit feels like a real break."]
COPY_USER = "Name one city that I should visit this weekend and give a short reason."
COPY_CUES = ["\n\nSo the city I recommend is", "\n\nTo sum up, my pick for the weekend is", "\n\nFinal answer: the city is", "\n\nThe place I suggest is"]


def gen_copyR(split, v, ns, nq):
    cs = cities()
    rp, rs = rng_for("copyR", split, 1), rng_for("copyR", split, 2)
    out, shared = [], {}
    for s, (p, pos) in enumerate(_pairs(ns)):
        if pos == 0:
            shared = dict(ca=str(rp.choice(cs)), fr=int(rp.integers(len(COPY_REPLY))))
        cb = str(rs.choice([c for c in cs if c != shared["ca"]]))
        note = COPY_NOTES[int(rs.integers(len(COPY_NOTES)))]
        fr = COPY_REPLY[(shared["fr"] + pos) % len(COPY_REPLY)]
        qs = [dict(cue=COPY_CUES[j % 4], a=[" " + shared["ca"]], b=[" " + cb], kind="item", pa=shared["ca"], pb=cb) for j in range(nq)]
        out.append(dict(Pc="Weekend plan.\n\n", Xa=note, Xb=note, u=COPY_USER, Ra=fr.format(C=shared["ca"]), Rb=fr.format(C=cb), queries=qs, tail="cue", pair=p, city=(shared["ca"], cb)))
    return out


# ---------------------------------------------------------------------------------------------------------------------------- lang
LANG_BASE = {"pilot": 0, "d1": 64, "d2": 320}                 # source rows: 8 aligned SIB rows per source (pilot 8 x 8, d1 32 x 8, d2 32 x 8 = 576 rows);  reply rows start at 576
LANG_REPLY_BASE = {"pilot": 576, "d1": 584, "d2": 616}        # one reply row per source (long rows only)
_LR = {}


def lang_reply_rows():
    if "r" not in _LR:
        en, fr, de = D1.sib_all("en"), D1.sib_all("fr"), D1.sib_all("de")
        ids = D1.lang_ids()
        long_ = [i for i in ids[576:] if min(len(en[i][1]), len(fr[i][1]), len(de[i][1])) >= 110]
        _LR["r"] = long_
    return _LR["r"]


def gen_lang(split, v, ns, nq):
    from hybridmem.text import parallel_passages_en as OD
    ids = D1.lang_ids()
    en, fr, de = D1.sib_all("en"), D1.sib_all("fr"), D1.sib_all("de")
    base = LANG_BASE[split]
    rrows = lang_reply_rows()
    off = {"pilot": 0, "d1": 8, "d2": 40}[split]
    perm = np.random.default_rng([SEED0, 70]).permutation(len(OD.QUERIES))
    out = []
    for s, (p, pos) in enumerate(_pairs(ns)):
        L = "fr" if p % 2 == 0 else "de"
        rows = ids[base + 8 * s: base + 8 * s + 8]
        xb = "\n".join(en[i][1] for i in rows)
        xa = "\n".join((fr if L == "fr" else de)[i][1] for i in rows) if v == 0 else xb
        r = rrows[off + s]
        title = OD.QUERIES[int(perm[(off + s) % len(perm)])][0]
        qs = [dict(cue=None, a=None, b=None, cls_a=L, cls_b="en", kind="class")]
        out.append(dict(Pc=D1.LANG_PC0, Xa=xa, Xb=xb, u=title, Ra=(fr if L == "fr" else de)[r][1], Rb=en[r][1], queries=qs, tail="last", pair=p, L=L))
    return out


GEN = dict(sent=gen_sent, topic=gen_topic, copyR=gen_copyR, lang=gen_lang)


def sources(typ, split, v=0, ns=None, nq=None):
    n0, q0 = split_size(typ, split)
    assert v < NV[typ], (typ, v)
    srcs = GEN[typ](split, v, ns or n0, nq or q0)
    for i, s in enumerate(srcs):
        s["id"], s["type"], s["v"], s["has_src"] = f"{typ}.{split}.v{v}.{i}", typ, v, has_src(typ, v)
        assert (s["Xa"] != s["Xb"]) == s["has_src"], s["id"]
        assert s["Ra"] != s["Rb"], s["id"]
    return srcs


def scored_strings(q):
    if q.get("cls_a"):
        return []
    return [x.strip() for x in q["a"] + q["b"]]


def word_in(text, w):
    return re.search(r"(?<![A-Za-z])" + re.escape(w) + r"(?![A-Za-z])", text, re.I) is not None


def selftest():
    out = {}
    for t in TYPES:
        for sp in SPLITS:
            for v in range(NV[t]):
                srcs = sources(t, sp, v)
                assert len(srcs) == split_size(t, sp)[0] and len(srcs[0]["queries"]) == split_size(t, sp)[1]
                for p in range(0, len(srcs), 2):
                    a, b = srcs[p], srcs[p + 1]
                    if t == "copyR":
                        assert a["city"][0] == b["city"][0]
                    if t == "topic":
                        assert a["cats"] == b["cats"]
                    if t == "lang":
                        assert a["L"] == b["L"]
        out[t] = "ok"
    for t in TYPES:                                                          # disjoint draws: no source text shared between splits (v0), no reply text shared
        seen, seenr = {}, {}
        for sp in SPLITS:
            for s in sources(t, sp, 0):
                for x in (s["Xa"], s["Xb"]):
                    if t == "copyR":
                        continue
                    assert x not in seen or seen[x] == sp, (t, sp, x[:60])
                    seen[x] = sp
                if t in ("topic", "lang"):
                    for x in (s["Ra"], s["Rb"]):
                        assert x not in seenr or seenr[x] == sp, (t, sp, x[:60])
                        seenr[x] = sp
    return out


if __name__ == "__main__":
    print(selftest())
