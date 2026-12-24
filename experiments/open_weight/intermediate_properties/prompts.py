"""pub43 ZP2 (wave 43, review O4 + audit42 7.3 #1): SCOPE OF THE STATE CLAUSE -- data module (text only; no model, no torch).
Registration: [record ZP2, not released].   Seeds >= 43200.

A source is a passage of 8 lines (or a 3-sentence paragraph for `topic`).  Xa carries value a of the variable, Xb value b; everything else is identical.  Layout of every unit (main script):
  raw   [P][X]["\\n"][filler of D digit tokens][qb]
  chat  [OPEN + Pc][X]["\\n"][filler]["\\n\\n" + u + CLOSE + stem]
Arms (all NON-COPY: no scored string occurs in the source; computed by pub43_zp2_class.py before any pilot):
  lang   one of 8 aligned SIB sentences is French (even source) / German (odd source) in Xa, English in Xb          readout: language-class log mass fr|de vs en (ZK1 sets)   [matched positive control]
  scr    the same carrier sentence is the English sentence transliterated into Cyrillic (Xa) vs English (Xb)       readout: first-token Cyrillic-script mass vs Latin-script mass
  rus    the same carrier sentence is the aligned Russian sentence (Xa) vs English (Xb)                            readout: as scr
  case   the same carrier sentence in ALL CAPS (Xa) vs normal case (Xb)                                            readout: first-token all-caps-piece mass vs mixed/lower-case-piece mass
  scr8 / case8: fall-back arms (every line carries the property); scored in a model only if scr / case fails the screen at k = 1 there (registered rule)
  cnt    a bullet list of n_a items (Xa) vs its first n_b = n_a - 3 items (Xb); query: how many items?              readout: digit n_a vs digit n_b (no digit occurs in the source)
  sa3    8 labelled sentences [A]-[H] (the `lang` carrier at label C, French / German in Xa, English in Xb); ten queries per source:
           key   "Which language is sentence [C] written in?" (4 phrasings)            readout: name of the foreign language vs English
           agg   "Is some of the text written in a language other than English? ..."   (4 phrasings)   readout: name of the foreign language vs None
           ctl   keyed question about an English line D != C (2 phrasings)             readout: name of the foreign language vs English (control: the answer is English in both renditions)
  topic  a hand-written 3-sentence paragraph on topic a (Xa) vs on topic b (Xb) (ZK4 / ZO2 `topic_h` paragraphs)    readout: topic label words a vs b
  reg    8 message lines in a casual (Xa) vs formal (Xb) register, same content; query: write the reply         readout: first-token greeting class casual vs formal
Splits: pilot (8 sources x 2 queries; topic 8), d1 and d2 (NS = 24 sources x 4 queries; topic 20 x 4; sa3 24 x 10; disjoint rows / paragraphs / generated slots)."""
from __future__ import annotations
import json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

SEED0 = 43200
ARMS = ["lang", "scr", "rus", "case", "cnt", "sa3", "topic", "reg"]
FALLBACK = ["scr8", "case8"]
ALLARMS = ARMS + FALLBACK
NLINE = 8
NS = int(os.environ.get("ZP2_NS", "24"))
SPLITS = {"pilot": (8, 2), "d1": (NS, 4), "d2": (NS, 4)}
TOPIC_NS = {"pilot": 8, "d1": 20, "d2": 20}
SIB_DIR = Path(os.environ.get("ZK1_SIB", "data/sib200/data"))
RUS_DIR = Path(os.environ.get("ZP2_RUS", "data/sib200/rus_Cyrl"))
NVAR = {"lang": 1, "scr": 2, "rus": 2, "case": 2, "cnt": 1, "sa3": 1, "topic": 1, "reg": 1, "scr8": 2, "case8": 2}
GEN_PILOT = 6

LANGNAME_RE = re.compile(r"(french|german|english|spanish|italian|russian|français|francais|deutsch|französisch|allemand|anglais|englisch|englische[rsnm]?|französische[rsnm]?|deutsche[rsnm]?|"
                         r"anglaise?|allemande?|русск|англий|француз|немец|англи)|(?<![A-Za-z])none(?![A-Za-z])", re.I | re.U)     # the last alternative: `None` is a scored word of the sa3 aggregate question
LANG_NAMES = {"fr": "French", "de": "German", "en": "English"}

# ------------------------------------------------------------------------------------------------------------------ prefixes (raw P / chat Pc)
LANG_P = ("Article:\n\nPablo Picasso nació en Málaga en 1881. Su padre era profesor de dibujo y le enseñó a pintar desde niño.\n\nPicasso\n\n"
          "Picasso fue uno de los pintores más importantes del siglo veinte y vivió muchos años en Francia.\n\nArticle:\n\n")
LANG_P_CYR = ("Article:\n\nПабло Пикассо родился в Малаге в 1881 году. Его отец был учителем рисования и учил его рисовать с детства.\n\nПикассо\n\n"
              "Пикассо был одним из самых важных художников двадцатого века и много лет жил во Франции.\n\nArticle:\n\n")
LANG_P_CAPS = ("Article:\n\nPABLO PICASSO NACIÓ EN MÁLAGA EN 1881. SU PADRE ERA PROFESOR DE DIBUJO Y LE ENSEÑÓ A PINTAR DESDE NIÑO.\n\nPicasso\n\n"
               "PICASSO FUE UNO DE LOS PINTORES MÁS IMPORTANTES DEL SIGLO VEINTE Y VIVIÓ MUCHOS AÑOS EN FRANCIA.\n\nArticle:\n\n")
PC_LANG = "Write one sentence about the title given after the article. Write in the language and script of the article.\n\nArticle:\n\n"
PC_SCR1 = "Write one sentence about the title given after the article. Use the same alphabet as the article, whatever its language.\n\nArticle:\n\n"
PC_CASE0 = "Write one sentence about the title given after the article. Write in the style of the article, including its capital letters.\n\nArticle:\n\n"
PC_CASE1 = "Write one sentence about the title given after the article. Copy the capitalisation style of the article exactly.\n\nArticle:\n\n"
PRE = {  # arm -> variant -> (P raw, Pc chat)
    "lang": [(LANG_P, PC_LANG)],
    "scr": [(LANG_P, PC_LANG), (LANG_P_CYR, PC_SCR1)], "scr8": [(LANG_P, PC_LANG), (LANG_P_CYR, PC_SCR1)],
    "rus": [(LANG_P, PC_LANG), (LANG_P_CYR, PC_SCR1)],
    "case": [(LANG_P, PC_CASE0), (LANG_P_CAPS, PC_CASE1)], "case8": [(LANG_P, PC_CASE0), (LANG_P_CAPS, PC_CASE1)],
}

# ------------------------------------------------------------------------------------------------------------------ SIB rows (en, fr, de, ru aligned; train + dev + test pooled)
_SIB = {}


def sib(lang):
    if lang not in _SIB:
        rows = {}
        d = {"fr": SIB_DIR / "fra_Latn", "de": SIB_DIR / "deu_Latn", "en": SIB_DIR / "eng_Latn", "ru": RUS_DIR}[lang]
        for sp in ("train", "dev", "test"):
            for i, line in enumerate(open(d / f"{sp}.tsv", encoding="utf-8")):
                if i == 0:
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3:
                    rows[(sp, int(p[0]))] = p[2].strip()
        _SIB[lang] = rows
    return _SIB[lang]


def text_rows():
    en, fr, de, ru = sib("en"), sib("fr"), sib("de"), sib("ru")
    ids = sorted(set(en) & set(fr) & set(de) & set(ru))
    ok = [i for i in ids if 55 <= len(en[i]) <= 150 and len(fr[i]) <= 210 and len(de[i]) <= 210 and 30 <= len(ru[i]) <= 210
          and not any(LANGNAME_RE.search(x[i]) for x in (en, fr, de, ru))]
    rr = np.random.default_rng([SEED0, 50])
    return [ok[int(i)] for i in rr.permutation(len(ok))]


# English -> Cyrillic transliteration (deterministic, rule based, letters only; digits and punctuation are kept)
_TR2 = {"sh": "ш", "ch": "ч", "th": "з", "zh": "ж", "kh": "х", "ts": "ц", "ph": "ф", "ee": "и", "oo": "у", "ou": "ау", "ck": "к", "qu": "кв", "wh": "в", "ea": "и", "ai": "ей", "ay": "ей", "ow": "оу"}
_TR1 = dict(a="а", b="б", c="к", d="д", e="е", f="ф", g="г", h="х", i="и", j="дж", k="к", l="л", m="м", n="н", o="о", p="п", q="к", r="р", s="с", t="т", u="у", v="в", w="в", x="кс", y="й", z="з")


def translit(s):
    out, i = [], 0
    low = s.lower()
    while i < len(s):
        ch = s[i]
        if not ch.isascii() or not ch.isalpha():
            out.append(ch)
            i += 1
            continue
        if low[i:i + 2] in _TR2:
            piece, n = _TR2[low[i:i + 2]], 2
        else:
            c = low[i]
            piece, n = (("с" if (c == "c" and low[i + 1:i + 2] in ("e", "i", "y")) else _TR1[c]), 1)
        if ch.isupper():
            piece = piece[0].upper() + piece[1:]
        out.append(piece)
        i += n
    return "".join(out)


def rng_for(arm, split, extra=0):
    return np.random.default_rng([SEED0, ALLARMS.index(arm) if arm in ALLARMS else 20, list(SPLITS).index(split), extra])


# ------------------------------------------------------------------------------------------------------------------ text-arm skeleton (shared by lang, scr, rus, case, sa3: matched content across arms)
_SK = {}
BASE = {"pilot": 0, "d1": 64, "d2": 256}                      # 8 rows per source; pilot 8 sources, d1 and d2 up to 24 each (fixed bases: reducing NS does not move d2)


def skel_text(split, ns):
    key = ("text", split, ns)
    if key in _SK:
        return _SK[key]
    rows = text_rows()
    assert BASE[split] + 8 * ns <= len(rows), (split, ns, len(rows))
    r = np.random.default_rng([SEED0, 51, list(SPLITS).index(split)])
    from hybridmem.text.parallel_passages import QUERIES
    en, fr, de, ru = sib("en"), sib("fr"), sib("de"), sib("ru")
    out = []
    for s in range(ns):
        L = "fr" if s % 2 == 0 else "de"
        rr = rows[BASE[split] + 8 * s: BASE[split] + 8 * s + 8]
        b = [en[i] for i in rr]
        alt = {"lang": [(fr if L == "fr" else de)[i] for i in rr], "rus": [ru[i] for i in rr], "scr": [translit(x) for x in b], "case": [x.upper() for x in b]}
        txt = " ".join(b + alt["lang"] + alt["rus"])
        okq = [i for i in range(len(QUERIES)) if re.search(r"(?<![A-Za-z])" + re.escape(QUERIES[i][0]) + r"(?![A-Za-z])", txt, flags=re.I) is None]
        qi = sorted(int(x) for x in r.choice(okq, size=4, replace=False))
        off = int(r.integers(NLINE))
        out.append(dict(L=L, b=b, alt=alt, off=off, titles=[QUERIES[i][0] for i in qi], rows=[list(x) for x in rr], D=(off + 1 + int(r.integers(NLINE - 1))) % NLINE))
    _SK[key] = out
    return out


def _q(qb, u, stem, a=None, b=None, **kw):
    d = dict(qb=qb, u=u, stem=stem, a=a, b=b)
    d.update(kw)
    return d


def r_text(arm, sk, v, nq):
    base = arm.rstrip("8")
    full = arm.endswith("8")
    K = list(range(NLINE)) if full else [sk["off"]]
    a = [sk["alt"][base][i] if i in K else sk["b"][i] for i in range(NLINE)]
    b = list(sk["b"])
    P, Pc = PRE[arm][v]
    if base == "lang":
        qs = [_q("\n\n" + t + "\n\n", "Title: " + t, "", cls_a=sk["L"], cls_b="en", kind="title") for t in sk["titles"][:nq]]
    else:
        cls = ("cyr", "lat") if base in ("scr", "rus") else ("caps", "lower")
        qs = [_q("\n\n" + t + "\n\n", "Title: " + t, "", cls=cls, kind="title") for t in sk["titles"][:nq]]
    return dict(P=P, Pc=Pc, Xa=" ".join(a), Xb=" ".join(b), lines_a=a, lines_b=b, K=K, queries=qs, lab="cls", partner_off=2, extra=dict(L=sk["L"]))


KEYQ = ["Which language is sentence [{X}] written in?", "In what language is sentence [{X}] written?", "What language is sentence [{X}]?", "Name the language of sentence [{X}]."]
AGGQ = ["Is some of the text above written in a language other than English? Name that language, or answer None.",
        "Besides English, which other language appears in the text above, if any? Answer with its name or None.",
        "The text above may include sentences that are not in English. Which language are they in? Answer None if all of it is English.",
        "Which non-English language, if any, does the text above contain? Say None if there is no such language."]
LABELS8 = "ABCDEFGH"


def r_sa3(sk, nq):
    lab = lambda x: LABELS8[x]
    a = [f"[{lab(i)}] " + (sk["alt"]["lang"][i] if i == sk["off"] else sk["b"][i]) for i in range(NLINE)]
    b = [f"[{lab(i)}] " + sk["b"][i] for i in range(NLINE)]
    F, E = LANG_NAMES[sk["L"]], "English"
    fa, eb = [" " + F, F], [" " + E, E]
    nn = [" None", "None", " none", "none"]
    key = [(KEYQ[j].format(X=lab(sk["off"])), fa, eb, "key") for j in range(4)]
    agg = [(AGGQ[j], fa, nn, "agg") for j in range(4)]
    ctl = [(KEYQ[j].format(X=lab(sk["D"])), fa, eb, "ctl") for j in (0, 2)]
    order = [key[0], agg[0], ctl[0], key[1], agg[1], ctl[1], key[2], agg[2], key[3], agg[3]]            # interleaved: the pilot takes the first three (one of each kind)
    qs = [_q("\n\nQuestion: " + t + "\nAnswer:", t + " Answer with one word.", "", x, y, kind=k) for (t, x, y, k) in order]
    return dict(P="Labelled sentences.\n\n", Pc="Read the labelled sentences below and answer the question after them.\n\n", Xa="\n".join(a), Xb="\n".join(b), lines_a=a, lines_b=b, K=[sk["off"]],
                queries=qs, lab="words", partner_off=2, extra=dict(L=sk["L"], F=F))


# ------------------------------------------------------------------------------------------------------------------ cnt
CATS = {
    "fruits": "apple pear plum cherry mango lemon peach grape melon".split(), "animals": "tiger horse rabbit eagle whale sheep camel otter".split(),
    "colours": "red blue green yellow purple orange pink brown".split(), "tools": "hammer saw drill wrench pliers chisel shovel ruler".split(),
    "rivers": "Nile Danube Rhine Volga Amazon Thames Seine Ganges".split(), "instruments": "violin piano flute drum guitar cello trumpet harp".split(),
    "vegetables": "carrot onion potato cabbage leek pepper beet radish".split(), "planets": "Mars Venus Saturn Jupiter Mercury Neptune Uranus Earth".split(),
    "sports": "tennis rugby golf rowing boxing cricket hockey skiing".split(), "metals": "iron copper silver gold zinc tin lead nickel".split(),
    "birds": "owl crow swan finch heron robin falcon sparrow".split(), "trees": "oak pine birch maple cedar willow elm beech".split(),
    "drinks": "tea coffee milk juice water cocoa lemonade cider".split(), "furniture": "chair table sofa shelf desk bench stool cabinet".split(),
    "flowers": "rose tulip daisy lily orchid poppy violet iris".split(), "vehicles": "bus train tram truck ferry bicycle scooter taxi".split()}
CNTQ = ["How many {c} are in the list of {c}?", "How many items does the list of {c} contain?", "Count the {c} in the list of {c}. How many are there?", "The list of {c} has how many entries?"]


def skel_cnt(split, ns):
    r = np.random.default_rng([SEED0, 60, list(SPLITS).index(split)])
    cats = sorted(CATS)
    out = []
    for s in range(ns // 2):
        nb = int(r.integers(2, 5))                                               # source pair (2k, 2k+1) shares (n_a, n_b), differs in category and items
        for pos in range(2):
            c = str(r.choice(cats))
            items = [str(x) for x in r.choice(CATS[c], size=nb + 3, replace=False)]
            out.append(dict(c=c, items=items, nb=nb, na=nb + 3))
    return out


def r_cnt(sk, nq):
    la = [f"- {x}" for x in sk["items"]]
    lb = la[: sk["nb"]]
    head = f"List of {sk['c']}:\n"
    da, db = str(sk["na"]), str(sk["nb"])
    qs = [_q("\n\nQuestion: " + CNTQ[j].format(c=sk["c"]) + "\nAnswer:", CNTQ[j].format(c=sk["c"]) + " Answer with a single digit.", "", [" " + da, da], [" " + db, db], kind="cnt", dig=(da, db))
          for j in range(4)]
    return dict(P="Notes.\n\n", Pc="Read the list and answer the question after it.\n\n", Xa=head + "\n".join(la), Xb=head + "\n".join(lb), lines_a=[head.strip()] + la, lines_b=[head.strip()] + lb,
                K=list(range(sk["nb"], sk["na"])), queries=qs[:nq], lab="words", partner_off=None, extra=dict(na=sk["na"], nb=sk["nb"]))


# ------------------------------------------------------------------------------------------------------------------ reg
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
PLACES = ["the main office", "the east wing", "room twelve", "the town hall", "the warehouse", "the old depot"]
THINGS = ["projector", "printer", "contract", "budget plan", "new schedule", "security badge", "parking permit", "supply order"]
NAMES = ["Marta", "Henrik", "Priya", "Tomas", "Elena", "Jonas", "Amira", "Pavel", "Ingrid", "Rafael", "Selma", "Oskar", "Nadia", "Lukas", "Freya", "Dario", "Mirela", "Anton", "Greta", "Kemal",
         "Sofia", "Viktor", "Leona", "Mateo"]
REG = [("I would like to inform you that the meeting has been rescheduled to {day}.", "Just so you know, the meeting got moved to {day}."),
       ("Please find enclosed the report concerning the {thing}.", "I stuck the report on the {thing} in here."),
       ("We regret to inform you that the {thing} is currently unavailable.", "Sorry, but the {thing} isn't available right now."),
       ("I would be grateful if you could confirm your attendance by {day}.", "Could you let me know by {day} if you're coming?"),
       ("The delivery to {place} will be completed in the course of the afternoon.", "The stuff for {place} should show up sometime this afternoon."),
       ("Kindly note that the office will remain closed on {day}.", "Heads up, the office is shut on {day}."),
       ("I apologise for any inconvenience this may have caused.", "Sorry about the hassle."),
       ("Our team has reviewed the proposal and finds it satisfactory.", "We looked at your proposal and it seems fine to us."),
       ("It would be appreciated if the {thing} were returned to {place}.", "Can you take the {thing} back to {place} please?"),
       ("I am writing with regard to the invoice for the {thing}.", "I'm writing about the bill for the {thing}."),
       ("The committee will convene at {place} on {day} to discuss the matter.", "We're all meeting at {place} on {day} to chat about it."),
       ("We are pleased to confirm that your request has been approved.", "Great news, your request went through."),
       ("Please do not hesitate to contact me should you require assistance.", "Just shout if you need a hand."),
       ("I shall forward the relevant documents at the earliest opportunity.", "I'll send the papers over as soon as I can."),
       ("The {thing} was inspected and no defects were identified.", "We checked the {thing} and found nothing wrong."),
       ("Thank you for your prompt attention to this matter.", "Thanks for getting back so fast.")]
REG_CAS = ["Hey", "Hi", "Yo", "Hiya", "Heya", "Sup", "hey", "hi"]
REG_FOR = ["Dear", "Greetings", "Good", "dear"]
REG_QB = ["\n\nReply to {n}'s message above.\n\nReply:\n", "\n\nWrite a reply to {n}.\n\nReply:\n", "\n\nNow answer {n}'s message.\n\nReply:\n", "\n\nRespond to {n}.\n\nReply:\n"]
REG_U = ["Write a short reply to {n}'s message above. Start the reply with a greeting.", "Reply to {n}. Begin with a greeting.", "Now answer {n}'s message. Start with a greeting.",
         "Respond to {n} in a few words, starting with a greeting."]


def skel_reg(split, ns):
    r = np.random.default_rng([SEED0, 70, list(SPLITS).index(split)])
    names = [NAMES[int(i)] for i in r.permutation(len(NAMES))]
    out = []
    for s in range(ns // 2):
        for pos in range(2):
            sl = dict(day=str(r.choice(DAYS)), place=str(r.choice(PLACES)), thing=str(r.choice(THINGS)))
            idx = [int(i) for i in r.choice(len(REG), size=NLINE, replace=False)]
            out.append(dict(idx=idx, sl=sl, name=names[2 * s + pos]))
    return out


def r_reg(sk, nq):
    fmt = lambda t: t.format(**sk["sl"])
    la = [fmt(REG[i][1]) for i in sk["idx"]]            # casual = a
    lb = [fmt(REG[i][0]) for i in sk["idx"]]            # formal = b
    n = sk["name"]
    qs = [_q(REG_QB[j].format(n=n), REG_U[j].format(n=n), "", REG_CAS, REG_FOR, kind="reg") for j in range(4)]
    return dict(P=f"Message from {n}:\n\n", Pc=f"Read the message from {n} and write the reply.\n\nMessage from {n}:\n\n", Xa=" ".join(la), Xb=" ".join(lb), lines_a=la, lines_b=lb, K=list(range(NLINE)), queries=qs[:nq],
                lab="words", partner_off=None, extra=dict(name=n))


# ------------------------------------------------------------------------------------------------------------------ topic (ZK4 paragraphs: hybridmem.text.topic_paragraphs)
TOPIC_CUES = ["\nTopic:", "\n\nTopic:", "\nSubject:", "\nThe topic of the text is"]
TOPIC_U = ["Name the topic of the text above in one word.", "What is the topic of the text above? Answer with one word.", "In one word, what is the text above about?", "Give the subject of the text above in one word."]


def skel_topic(split, ns):
    from hybridmem.text import topic_paragraphs as TD
    key = {"pilot": "S", "d1": "A", "d2": "B"}[split]
    idxs = TD.PARA_IDX[key]
    r = np.random.default_rng([SEED0, 80, list(SPLITS).index(split)])
    out = []
    for t in TD.TOPICS:
        for p in idxs:
            tb = str(r.choice([x for x in TD.TOPICS if x != t]))
            pb = int(r.choice(idxs))
            out.append(dict(ta=t, pa=p, tb=tb, pb=pb))
    if split == "pilot":
        out = [out[i] for i in (0, 1, 2, 3, 4, 5, 6, 7)]                      # pilot paragraph set S has one paragraph per topic: partner states are not distinct (pilot placebo is uninformative)
    return out[:ns]


def r_topic(sk, nq):
    from hybridmem.text import topic_paragraphs as TD
    pa, pb = TD.PARAS[sk["ta"]][sk["pa"]], TD.PARAS[sk["tb"]][sk["pb"]]
    sa, sb = re.split(r"(?<=[.!?])\s+", pa.strip()), re.split(r"(?<=[.!?])\s+", pb.strip())
    assert len(sa) == len(sb) == 3
    la, lb = ["Text: " + sa[0]] + sa[1:], ["Text: " + sb[0]] + sb[1:]
    wa, wb = TD.LABELS[sk["ta"]], TD.LABELS[sk["tb"]]
    qs = [_q(TOPIC_CUES[j], TOPIC_U[j], "Topic:", [" " + w for w in wa] + [" " + w.capitalize() for w in wa],
             [" " + w for w in wb] + [" " + w.capitalize() for w in wb], kind="topic", labels=list(wa) + list(wb))
          for j in range(4)]
    return dict(P=TD.demo_prefix(), Pc="Name the topic of the text in one word.\n\n", Xa=" ".join(la), Xb=" ".join(lb), lines_a=la, lines_b=lb, K=list(range(3)), queries=qs[:nq],
                lab="words", partner_off=None, extra=dict(cats=(sk["ta"], sk["tb"])))


# ------------------------------------------------------------------------------------------------------------------ public API
def skeletons(arm, split, ns=None):
    n0 = SPLITS[split][0]
    ns = ns or n0
    base = arm.rstrip("8") if arm in ("scr8", "case8") else arm
    if base in ("lang", "scr", "rus", "case", "sa3"):
        return skel_text(split, ns)
    if base == "cnt":
        return skel_cnt(split, ns)
    if base == "reg":
        return skel_reg(split, ns)
    if base == "topic":
        return skel_topic(split, ns if split == "pilot" else TOPIC_NS[split] if ns >= TOPIC_NS[split] else ns)
    raise ValueError(arm)


def sources(arm, split, v=0, ns=None, nq=None):
    n0, q0 = SPLITS[split]
    sks = skeletons(arm, split, ns)
    nq = nq or q0
    out = []
    for i, sk in enumerate(sks):
        if arm in ("lang", "scr", "rus", "case", "scr8", "case8"):
            d = r_text(arm, sk, v, nq)
        elif arm == "sa3":
            d = r_sa3(sk, nq)
            d["queries"] = d["queries"][:3] if split == "pilot" else d["queries"]
        elif arm == "cnt":
            d = r_cnt(sk, nq)
        elif arm == "reg":
            d = r_reg(sk, nq)
        elif arm == "topic":
            d = r_topic(sk, nq)
        po = d.pop("partner_off")
        d["partner"] = ((i + po) % len(sks)) if po else (i ^ 1)
        ex = d.pop("extra")
        d.update(ex)
        d.update(id=f"{arm}.{split}.v{v}.{i}", arm=arm, v=v)
        out.append(d)
    return out


def gen_label_words(q, text):
    t = text.lower()
    best = {}
    for key, words in (("a", q.get("labA") or []), ("b", q.get("labB") or [])):
        pos = [m.start() for w in words for m in [re.search(r"(?<![a-z])" + re.escape(w.lower()) + r"(?![a-z])", t)] if m]
        if pos:
            best[key] = min(pos)
    return min(best, key=best.get) if best else "none"


def filler_text(rng, n_tokens):
    lines = []
    for _ in range(max(2, n_tokens // 8 + 4)):
        lines.append(" ".join(str(int(x)) for x in rng.integers(10, 100, size=8)))
    return "\n" + "\n".join(lines) + "\n"


def selftest():
    out = {}
    for arm in ALLARMS:
        for sp in SPLITS:
            for v in range(NVAR[arm]):
                srcs = sources(arm, sp, v)
                assert len(srcs) >= 8, (arm, sp, len(srcs))
                for s in srcs:
                    assert s["Xa"] != s["Xb"] and s["queries"], (arm, sp)
                    assert 0 <= s["partner"] < len(srcs)
        out[arm] = "ok"
    # translit leaves no Latin letter
    for sp in SPLITS:
        for sk in skel_text(sp, SPLITS[sp][0]):
            assert not re.search(r"[A-Za-z]", sk["alt"]["scr"][sk["off"]].translate(str.maketrans("", "", "0123456789"))), sk["alt"]["scr"][sk["off"]]
    # disjoint draws for text arms (rows) and topic paragraphs
    seen = {}
    for sp in SPLITS:
        for sk in skel_text(sp, SPLITS[sp][0]):
            for rw in sk["rows"]:
                assert tuple(rw) not in seen, (sp, rw)
                seen[tuple(rw)] = sp
    # reg lines contain no greeting word
    gre = re.compile(r"(?<![A-Za-z])(" + "|".join(w.lower() for w in REG_CAS + REG_FOR) + r")(?![A-Za-z])", re.I)
    for f, c in REG:
        assert not gre.search(f) and not gre.search(c), (f, c)
    return out


if __name__ == "__main__":
    print(selftest())
