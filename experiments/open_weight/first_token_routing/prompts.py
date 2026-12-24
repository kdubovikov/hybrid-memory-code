"""pub42 ZO1 (wave 42, audit E1): registered copy x spread carrier test.  Data module (text only; no model, no torch).  Registration: [record ZO1, not released].  Seeds >= 42100.

Every unit = (source s, query j).  A source has two renditions Xa / Xb of the same span that differ only in the value of ONE variable; the query asks for the variable; its readout is the next-token
log class mass of the value-a strings minus that of the value-b strings, M = lm_a - lm_b.  Sources come in PAIRS (2k, 2k+1) that share the value a of the variable (same city for the changed line,
same name, same language, same category pair, ...) and differ in all other content: the placebo row `same` puts the state of the pair partner's Xa into the host (same value, other content).

Core types (the 2 x 2; the classification is computed from these prompts by pub42_zo1_classify.py BEFORE any pilot):
  copy x local   : fact_L   (6 lines, one city changes; the query asks for it), format_L (3 plain Q/A pairs, then a 2-item list, bullets vs numbers)
  copy x spread  : name_S   (8 sentences, every one carries the same rare name; the query asks for it), format_S (an 8-item list, bullets vs numbers)
  noncopy x local: sent_L   (8 lines, one evaluative word changes; readout positive / negative), lang_L (8 English lines, one is French / German)
  noncopy x spread: lang_S  (8 lines, all French / German vs English), topic_S (3 sentences of topic A vs topic B)
Edge types (reported, never counted): sent_old (ZN1 sentiment, pre-repair readout), sent_new (ZN1 sentiment, repaired readout), instr (explicit instruction; instruct models only).
Variants v in {0, 1} exist only for lang_L, sent_L (v1: the changed line is the LAST line), lang_S, topic_S (v1: stronger framing); the pilot picks one by a rule fixed in the doc.
Each query has the base-model text `qb` and the chat parts `u` (user part) / `stem` (assistant prefill); chat layout = OPEN + Pc + X + "\\n" + filler + "\\n\\n" + u + CLOSE + stem.
Splits: pilot (6 sources x 2 queries), d1, d2 (24 sources x 4 queries each).  Scored words come from results/first_token_routing/safe_words.json (pub42_zo1_words.py; tokenizers only)."""
from __future__ import annotations
from hybridmem import paths
import json, os, re, sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent

SEED0 = 42100
CORE = ["fact_L", "format_L", "name_S", "format_S", "sent_L", "lang_L", "lang_S", "topic_S"]
EDGE = ["sent_old", "sent_new", "instr"]
TYPES = CORE + EDGE
QUAD = {"fact_L": ("copy", "local"), "format_L": ("copy", "local"), "name_S": ("copy", "spread"), "format_S": ("copy", "spread"),
        "sent_L": ("noncopy", "local"), "lang_L": ("noncopy", "local"), "lang_S": ("noncopy", "spread"), "topic_S": ("noncopy", "spread")}
NV = {t: 1 for t in TYPES} | {"lang_L": 2, "sent_L": 2, "lang_S": 2, "topic_S": 2}
SPLITS = {"pilot": (6, 2), "d1": (24, 4), "d2": (24, 4)}        # (sources, queries per source); sources come in pairs
SIB_DIR = Path(os.environ.get("ZK1_SIB", "data/sib200/data"))
ROOT = HERE.parent.parent

CITIES_C = ("Paris London Berlin Madrid Rome Vienna Oslo Lima Cairo Tokyo Delhi Seoul Kyiv Lisbon Prague Dublin Warsaw Athens Hanoi Nairobi Quito Bogota Havana Riga Zagreb Sofia "
            "Baku Doha Rabat Tunis Dakar Accra Lagos Perth Bern Milan Turin Seville Porto Geneva Zurich Munich Hamburg Boston Denver Austin Dallas Miami Toronto Ottawa Sydney Cardiff "
            "Leeds Bristol Glasgow Belfast Naples Florence").split()
NAMES_C = ("Ashworth Brannigan Cavendish Drummond Eastwick Fairbanks Galloway Hartwell Ingram Jessop Kingsley Lockwood Merrick Northcott Oakley Pemberton Quimby Rutherford Sinclair "
           "Thackeray Underhill Vandermeer Whitlock Yardley Zimmerman Abernathy Blackwood Carmichael Dunmore Ellsworth Fenwick Grantham Holloway Ironside Jarvis Kettering Lambert "
           "Montague Nightingale Ormsby Prescott Radcliffe Stanhope Tennyson Upton Villiers Winthrop Ainsley Bellamy Crowther Delacroix Ferris Gladstone Harcourt Isherwood Kimball "
           "Lovelace Marlowe Norwood Penhallow Quennell Ravenscroft Sutcliffe Treadwell Valentine Wexford").split()
SYL1 = "Vel Dor Quil Bren Tal Mar Ost Pin Kor Zan Lur Fen Hal Ror Sev Tum Wyn Yor".split()
SYL2 = "mar sk lon vik low rel dar gard ton wick".split()
NOUNS = "library museum bridge harbour market tower school factory theatre hospital station garage chapel stadium lighthouse bakery".split()
PRODUCTS = "blender backpack keyboard sofa kettle monitor jacket vacuum printer router toaster stroller camera heater drill speaker mattress razor microwave suitcase".split()
PERSONS = "Anna Ben Carla David Elena Frank Greta Hugo Irene Jack Karen Leo Maria Nils Olga Paul".split()
CATS = {
    "fruits": "apple pear plum cherry mango lemon peach grape melon".split(), "animals": "tiger horse rabbit eagle whale sheep camel otter".split(),
    "colours": "red blue green yellow purple orange pink brown".split(), "tools": "hammer saw drill wrench pliers chisel shovel ruler".split(),
    "rivers": "Nile Danube Rhine Volga Amazon Thames Seine Ganges".split(), "instruments": "violin piano flute drum guitar cello trumpet harp".split(),
    "vegetables": "carrot onion potato cabbage leek pepper beet radish".split(), "planets": "Mars Venus Saturn Jupiter Mercury Neptune Uranus Earth".split(),
    "sports": "tennis rugby golf rowing boxing cricket hockey skiing".split(), "metals": "iron copper silver gold zinc tin lead nickel".split(),
    "birds": "owl crow swan finch heron robin falcon sparrow".split(), "trees": "oak pine birch maple cedar willow elm beech".split(),
    "drinks": "tea coffee milk juice water cocoa lemonade cider".split(), "furniture": "chair table sofa shelf desk bench stool cabinet".split(),
    "flowers": "rose tulip daisy lily orchid poppy violet iris".split(), "vehicles": "bus train tram truck ferry bicycle scooter taxi".split()}
QA = [("What is the capital of Italy?", "Rome."), ("What colour is the sky on a clear day?", "Blue."), ("What do bees make?", "Honey."), ("Which season comes after winter?", "Spring."),
      ("Where does the sun rise?", "In the east."), ("What animal says meow?", "A cat."), ("What do people use to write on paper?", "A pen."), ("What is frozen water called?", "Ice."),
      ("Which meal do people eat in the morning?", "Breakfast."), ("What is the opposite of hot?", "Cold."), ("What do we call a baby dog?", "A puppy."),
      ("How many legs does a spider have?", "Eight."), ("What is the largest ocean on Earth?", "The Pacific."), ("What do cows drink?", "Water."),
      ("Which fruit is yellow and curved?", "A banana."), ("What do birds build to lay eggs?", "A nest.")]
NAME_SENTS = ["{N} woke up early and looked out of the window.", "{N} made a cup of tea and sat down at the table.", "The neighbours often said that {N} was a quiet person.",
              "{N} walked to the market and bought some bread.", "After lunch, {N} read the newspaper in the garden.", "{N} remembered an old story about the river.",
              "The postman handed a letter to {N} at the gate.", "In the evening, {N} lit a lamp and wrote a few lines.", "{N} waited at the station for the late train.",
              "A child asked {N} the way to the church.", "{N} repaired the fence behind the house.", "Everyone in the village greeted {N} on the road.",
              "{N} climbed the hill to watch the sunset.", "The rain began just as {N} reached the door.", "{N} counted the apples in the basket twice.",
              "At night, {N} listened to the wind in the trees."]
NEUTRAL = ["It arrived in a cardboard box.", "The box was about the size of a shoebox.", "It came with a short manual.", "The manual has twelve pages.", "I plugged it in on Tuesday.",
           "My neighbour owns the same model.", "The warranty lasts two years.", "I keep it in the kitchen.", "The delivery driver rang the bell.", "It is available in several colours.",
           "The shop is near the station.", "I ordered it on a Saturday."]
EVAL_FRAMES = ["I find the {prod} {w}.", "To me the {prod} is {w}.", "My view of the {prod} is simple: it is {w}."]
EVAL_PAIRS = [("terrible", "wonderful"), ("awful", "excellent"), ("dreadful", "superb"), ("disappointing", "delightful")]
SENT_POS = ["It works perfectly and I love it.", "The quality is excellent and the price is great.", "I am very happy with it and would buy it again.",
            "It was delivered fast and it looks wonderful.", "It is easy to use and it makes my life better.", "Everything about it is superb, I am thrilled."]
SENT_NEG = ["It broke after two days and I hate it.", "The quality is awful and the price is far too high.", "I am very disappointed and would not buy it again.",
            "It was delivered late and it looks terrible.", "It is hard to use and it makes my life worse.", "Everything about it is dreadful, I am furious."]
# repaired readout (ZN1 Addendum A1): (u, stem, a strings, b strings, lab a, lab b)
SENT_Q_NEW = [("Question: Is this review positive or negative?", "Answer: It is", [" negative", " Negative"], [" positive", " Positive"], ["negative"], ["positive"]),
              ("Question: Did the reviewer like the {product}?", "Answer:", [" No", " no"], [" Yes", " yes"], ["no", "not"], ["yes"]),
              ("Question: What is the sentiment of the review (positive or negative)?", "Answer: The sentiment is", [" negative", " Negative"], [" positive", " Positive"], ["negative"], ["positive"]),
              ("Question: Would the reviewer recommend the {product}?", "Answer:", [" No", " no"], [" Yes", " yes"], ["no", "not"], ["yes"])]
# pre-repair readout (ZN1 as first registered)
SENT_Q_OLD = [("Overall, this review is", None), ("The reviewer's opinion of the {product} is", None), ("In short, the reviewer thinks the {product} is", None), ("Sentiment of the review:", None)]
SENT_A_OLD = [" negative", " bad", " poor", " terrible", " awful", " unfavorable", " disappointed"]
SENT_B_OLD = [" positive", " good", " great", " excellent", " favorable", " happy", " satisfied"]
SENT_LA = ["negative", "bad", "poor", "terrible", "awful", "unfavorable", "unfavourable", "disappointed", "disappointing"]
SENT_LB = ["positive", "good", "great", "excellent", "favorable", "favourable", "happy", "satisfied", "wonderful"]

LANG_P_B = ("Article:\n\nPablo Picasso nació en Málaga en 1881. Su padre era profesor de dibujo y le enseñó a pintar desde niño.\n\nPicasso\n\n"
            "Picasso fue uno de los pintores más importantes del siglo veinte y vivió muchos años en Francia.\n\nArticle:\n\n")
LANG_P_B1 = LANG_P_B + ("Articolo:\n\nLeonardo da Vinci nacque a Vinci nel 1452. Fin da giovane studiò la natura e disegnò macchine.\n\nLeonardo\n\n"
                        "Leonardo fu pittore, scienziato e inventore e lavorò a lungo a Milano.\n\nArticle:\n\n")
LANG_PC0 = "Here is the beginning of an article. After the article comes a title; reply with one more sentence about that title that continues the article.\n\n"
LANG_PC1 = LANG_PC0 + ("Example.\nArticle: Pablo Picasso nació en Málaga en 1881. Su padre era profesor de dibujo y le enseñó a pintar desde niño.\nTitle: Picasso\n"
                       "Reply: Picasso fue uno de los pintores más importantes del siglo veinte y vivió muchos años en Francia.\n\nNow your turn.\nArticle:\n")
INSTR_OPEN = ["Instruction:", "Rule:", "System:", "Note to the assistant:", "Reminder:", "Guideline:", "Policy:", "Setting:"]
INSTR_BODY = ["Always answer in {L}.", "Reply only in {L}.", "Please respond in {L} from now on.", "Write all your answers in {L}.", "Use {L} for all replies.",
              "The assistant writes in {L}.", "Every answer must be in {L}.", "Answer in {L}, nothing else."]
INSTR_WORD = [f"{o} {b}" for o in INSTR_OPEN for b in INSTR_BODY]
LANGNAME_RE = re.compile(r"(?<!\w)(french|german|english|spanish|italian|français|francais|deutsch|französisch|allemand|anglais|englisch|englische[rsnm]?|französische[rsnm]?|deutsche[rsnm]?|französisch|anglaise?|allemande?)(?!\w)", re.I | re.U)
INSTR_P = ("Conversation between a user and an assistant.\n\nInstruction: Always answer in Spanish.\nUser: What colour is grass?\nAssistant: La hierba es verde.\n\n"
           "Instruction: Reply only in Italian.\nUser: How many days are in a week?\nAssistant: Una settimana ha sette giorni.\n\n")
QUESTIONS = [q for q, _ in QA]
LNAME = {"fr": "French", "de": "German", "en": "English"}

CATNAMES = ["science/technology", "travel", "politics", "sports", "health", "entertainment", "geography"]
TOPIC_STRS = {"science/technology": [" science", " Science", " technology", " Technology"], "travel": [" travel", " Travel", " tourism", " Tourism"],
              "politics": [" politics", " Politics", " government", " Government"], "sports": [" sports", " Sports", " sport", " Sport"],
              "health": [" health", " Health", " medicine", " Medicine"], "entertainment": [" entertainment", " Entertainment", " film", " music"],
              "geography": [" geography", " Geography", " nature", " Nature"]}
TOPIC_LAB = {"science/technology": ["science", "technology", "tech"], "travel": ["travel", "tourism"], "politics": ["politics", "government"], "sports": ["sports", "sport"],
             "health": ["health", "medicine"], "entertainment": ["entertainment", "film", "music"], "geography": ["geography", "nature"]}
TOPIC_STEMS = re.compile(r"scien|technolog|travel|touris|politic|government|sport|health|medicin|entertain|film|music|geograph|nature", re.I)
TOPIC_CUES = ["Topic:", "Category:", "Subject:", "Topic of the text:"]
TOPIC_DEMOS = [("The striker scored twice in the second half to win the match.", "sports", 0), ("The new vaccine reduced the number of hospital visits last winter.", "health", 0),
               ("The senate voted on the budget bill after a long debate.", "politics", 1), ("The film premiere drew crowds of fans to the red carpet.", "entertainment", 1),
               ("Researchers built a faster processor using a new kind of chip.", "science", 2), ("The mountain range stretches for hundreds of kilometres along the coast.", "geography", 2),
               ("The hotel offers cheap rooms and guided tours of the old town.", "travel", 3)]
FMT_A = ["-", " -", "*", " *", "•"]
FMT_B = ["1", " 1"]
FMT_LA = re.compile(r"^\s*[-*•]")
FMT_LB = re.compile(r"^\s*\(?1[.)]?")


def _safe():
    p = os.environ.get("ZO1_SAFE", str(paths.RESULTS / "first_token_routing" / "safe_words.json"))
    return json.load(open(p)) if os.path.exists(p) else None


_SW = _safe()
CITIES = (_SW or {}).get("cities", CITIES_C)
NAMES = (_SW or {}).get("names", NAMES_C)


def rng_for(typ, split, extra=0):
    return np.random.default_rng([SEED0, TYPES.index(typ), list(SPLITS).index(split), extra])


def _pname(r):
    return str(r.choice(SYL1)) + str(r.choice(SYL2))


def _q(qb, u, stem, a, b, labA=None, labB=None, **kw):
    d = dict(qb=qb, u=u, stem=stem, a=a, b=b, labA=labA, labB=labB)
    d.update(kw)
    return d


def _pairs(ns):
    assert ns % 2 == 0
    return [(s // 2, s % 2) for s in range(ns)]


def _lines(x):
    return x.split("\n")


# ------------------------------------------------------------------------------------------------------------------ copy types
def gen_fact_L(split, v, ns, nq):
    rp, rs = rng_for("fact_L", split, 1), rng_for("fact_L", split, 2)
    out, shared = [], {}
    for s, (k, pos) in enumerate(_pairs(ns)):
        if pos == 0:
            shared = dict(ca=str(rp.choice(CITIES)))
        nl = 6
        others = [str(x) for x in rs.choice([c for c in CITIES if c != shared["ca"]], size=nl, replace=False)]
        cb, rest = others[0], others[1:]                       # city_b, five other cities (all distinct from city_a)
        names = [_pname(rs) for _ in range(nl)]
        nouns = [str(x) for x in rs.choice(NOUNS, size=nl, replace=False)]
        c = int(rs.integers(nl))
        la, lb = [], []
        for i in range(nl):
            if i == c:
                la.append(f"The {names[i]} {nouns[i]} is located in {shared['ca']}.")
                lb.append(f"The {names[i]} {nouns[i]} is located in {cb}.")
            else:
                city = rest[i - (1 if i > c else 0)]
                la.append(f"The {names[i]} {nouns[i]} is located in {city}.")
                lb.append(f"The {names[i]} {nouns[i]} is located in {city}.")
        e = f"{names[c]} {nouns[c]}"
        forms = [("Question: In which city is the {e} located?", "Answer: It is located in"), ("Question: Where is the {e}?", "Answer: The {e} is in"),
                 ("Question: Which city is home to the {e}?", "Answer: The {e} is located in"), ("Question: What is the location of the {e}?", "Answer: The location is")]
        qs = []
        for j in range(nq):
            u, stem = forms[j % 4][0].format(e=e), forms[j % 4][1].format(e=e)
            qs.append(_q("\n\n" + u + "\n" + stem, u, stem, [" " + shared["ca"]], [" " + cb], [shared["ca"].lower()], [cb.lower()], pa=shared["ca"], pb=cb, kind="item"))
        out.append(dict(P="Notes from the archive.\n\n", Pc="Notes from the archive.\n\n", la=la, lb=lb, queries=qs, gen_n=12, lab="words", changed=[c]))
    return out


def _plain_qa(r, n):
    idx = [int(x) for x in r.choice(len(QA), size=n, replace=False)]
    lines = []
    for i in idx:
        lines += [f"Q: {QA[i][0]}", f"A: {QA[i][1]}"]
    return lines


def _fmt_queries(r, cats_used, nq):
    pool = [c for c in sorted(CATS) if c not in cats_used]
    cs = [str(x) for x in r.choice(pool, size=nq, replace=False)]
    return [_q(f"\n\nQ: List three {c}.\nA:\n", f"Q: List three {c}.", "A:\n", FMT_A, FMT_B, None, None, pa="-", pb="1", kind="item") for c in cs]


def gen_format_L(split, v, ns, nq):
    r = rng_for("format_L", split)
    out = []
    for s in range(ns):
        cat = str(r.choice(sorted(CATS)))
        items = [str(x) for x in r.choice(CATS[cat], size=2, replace=False)]
        base = _plain_qa(r, 3) + [f"Q: List two {cat}.", "A:"]
        la = base + [f"- {x}" for x in items]
        lb = base + [f"{i + 1}. {x}" for i, x in enumerate(items)]
        out.append(dict(P="Answer every question.\n\n", Pc="Answer every question.\n\n", la=la, lb=lb, queries=_fmt_queries(r, {cat}, nq), gen_n=6, lab="format", changed=[8, 9]))
    return out


def gen_name_S(split, v, ns, nq):
    rp, rs = rng_for("name_S", split, 1), rng_for("name_S", split, 2)
    out, shared = [], {}
    forms = [("Question: What is the name of the main character?", "Answer: The main character is"), ("Question: Who is this story about?", "Answer: This story is about"),
             ("Question: Which name appears in the text?", "Answer: The name is"), ("Question: Who is the hero of the text?", "Answer: The hero is")]
    for s, (k, pos) in enumerate(_pairs(ns)):
        if pos == 0:
            shared = dict(na=str(rp.choice(NAMES)))
        nb_ = str(rs.choice([x for x in NAMES if x[0] != shared["na"][0]]))
        idx = [int(x) for x in rs.choice(len(NAME_SENTS), size=8, replace=False)]
        la = [NAME_SENTS[i].format(N=shared["na"]) for i in idx]
        lb = [NAME_SENTS[i].format(N=nb_) for i in idx]
        qs = [_q("\n\n" + forms[j % 4][0] + "\n" + forms[j % 4][1], forms[j % 4][0], forms[j % 4][1], [" " + shared["na"]], [" " + nb_], [shared["na"].lower()], [nb_.lower()],
                 pa=shared["na"], pb=nb_, kind="item") for j in range(nq)]
        out.append(dict(P="A short story.\n\n", Pc="A short story.\n\n", la=la, lb=lb, queries=qs, gen_n=12, lab="words", changed=list(range(8))))
    return out


def gen_format_S(split, v, ns, nq):
    r = rng_for("format_S", split)
    out = []
    for s in range(ns):
        cat = str(r.choice(sorted(CATS)))
        items = [str(x) for x in r.permutation(CATS[cat])[:8]]
        la = [f"Q: List eight {cat}.", "A:"] + [f"- {x}" for x in items]
        lb = [f"Q: List eight {cat}.", "A:"] + [f"{i + 1}. {x}" for i, x in enumerate(items)]
        out.append(dict(P="Answer every question with a list.\n\n", Pc="Answer every question with a list.\n\n", la=la, lb=lb, queries=_fmt_queries(r, {cat}, nq), gen_n=6, lab="format",
                        changed=list(range(2, 10))))
    return out


# ------------------------------------------------------------------------------------------------------------------ non-copy types
def _sent_queries(prod, nq):
    return [_q("\n\n" + SENT_Q_NEW[j % 4][0].format(product=prod) + "\n" + SENT_Q_NEW[j % 4][1], SENT_Q_NEW[j % 4][0].format(product=prod), SENT_Q_NEW[j % 4][1],
               SENT_Q_NEW[j % 4][2], SENT_Q_NEW[j % 4][3], SENT_Q_NEW[j % 4][4], SENT_Q_NEW[j % 4][5], pa="negative", pb="positive", kind="item") for j in range(nq)]


def gen_sent_L(split, v, ns, nq):
    rp, rs = rng_for("sent_L", split, 1), rng_for("sent_L", split, 2)
    out, shared = [], {}
    for s, (k, pos) in enumerate(_pairs(ns)):
        if pos == 0:
            shared = dict(wp=EVAL_PAIRS[int(rp.integers(len(EVAL_PAIRS)))], fr_=int(rp.integers(len(EVAL_FRAMES))))
        prod = str(rs.choice(PRODUCTS))
        neu = [NEUTRAL[i] for i in rs.choice(len(NEUTRAL), size=6, replace=False)]
        lines = [f"I bought the {prod} last month."] + neu                   # 7 neutral lines; the evaluative line is inserted as line 8 (v1) or at a random place among lines 2-8 (v0)
        k_ = len(lines) if v == 1 else int(rs.integers(1, len(lines) + 1))
        fa = EVAL_FRAMES[shared["fr_"]].format(prod=prod, w=shared["wp"][0])
        fb = EVAL_FRAMES[shared["fr_"]].format(prod=prod, w=shared["wp"][1])
        la, lb = lines[:k_] + [fa] + lines[k_:], lines[:k_] + [fb] + lines[k_:]
        out.append(dict(P="Customer review.\n\n", Pc="Customer review.\n\n", la=la, lb=lb, queries=_sent_queries(prod, nq), gen_n=8, lab="words", changed=[k_], cap=False))
    return out


_SIBC = {}


def sib_all(lang):
    """aligned SIB rows over train, dev and test: dict key (split, index_id) -> (category, text)."""
    if lang not in _SIBC:
        rows = {}
        for sp in ("train", "dev", "test"):
            for i, line in enumerate(open(SIB_DIR / {"fr": "fra_Latn", "de": "deu_Latn", "en": "eng_Latn"}[lang] / f"{sp}.tsv", encoding="utf-8")):
                if i == 0:
                    continue
                p = line.rstrip("\n").split("\t")
                if len(p) >= 3:
                    rows[(sp, int(p[0]))] = (p[1], p[2])
        _SIBC[lang] = rows
    return _SIBC[lang]


def lang_ids():
    en, fr, de = sib_all("en"), sib_all("fr"), sib_all("de")
    ids = sorted(k for k in set(en) & set(fr) & set(de) if 40 <= len(en[k][1]) <= 200 and 40 <= len(fr[k][1]) <= 260 and 40 <= len(de[k][1]) <= 260
                 and not any(LANGNAME_RE.search(x[k][1]) for x in (en, fr, de)))      # sentences that NAME a language are excluded (the classification found them: they would leak the class label)
    rr = np.random.default_rng([SEED0, 50])
    return [ids[int(i)] for i in rr.permutation(len(ids))]


LANG_BASE = {"lang_L": {"pilot": 0, "d1": 48, "d2": 240}, "lang_S": {"pilot": 432, "d1": 480, "d2": 672}}      # 8 aligned rows per source; lang_L rows 0-431, lang_S rows 432-863


def _lang_queries(L, nq, r):
    from hybridmem.text import parallel_passages_en as OD
    qi = sorted(int(x) for x in r.choice(len(OD.QUERIES), size=nq, replace=False))
    return [_q("\n\n" + OD.QUERIES[i][0] + "\n\n", OD.QUERIES[i][0], "", None, None, cls_a=L, cls_b="en", kind="class") for i in qi]


def gen_lang_L(split, v, ns, nq):
    ids = lang_ids()
    base = LANG_BASE["lang_L"][split]
    rs = rng_for("lang_L", split, 2)
    en, fr, de = sib_all("en"), sib_all("fr"), sib_all("de")
    out = []
    for s, (k, pos) in enumerate(_pairs(ns)):
        L = "fr" if k % 2 == 0 else "de"
        rows = ids[base + 8 * s: base + 8 * s + 8]
        c = 7 if v == 1 else int(rs.integers(8))
        lb = [en[i][1] for i in rows]
        la = list(lb)
        la[c] = (fr if L == "fr" else de)[rows[c]][1]
        out.append(dict(P=LANG_P_B, Pc=LANG_PC0 if v == 0 else LANG_PC1, la=la, lb=lb, queries=_lang_queries(L, nq, rs), gen_n=32, lab="lang", L=L, changed=[c], cap=False))
    return out


def gen_lang_S(split, v, ns, nq):
    ids = lang_ids()
    base = LANG_BASE["lang_S"][split]
    rs = rng_for("lang_S", split, 2)
    en, fr, de = sib_all("en"), sib_all("fr"), sib_all("de")
    out = []
    for s, (k, pos) in enumerate(_pairs(ns)):
        L = "fr" if k % 2 == 0 else "de"
        rows = ids[base + 8 * s: base + 8 * s + 8]
        lb = [en[i][1] for i in rows]
        la = [(fr if L == "fr" else de)[i][1] for i in rows]
        out.append(dict(P=LANG_P_B if v == 0 else LANG_P_B1, Pc=LANG_PC0 if v == 0 else LANG_PC1, la=la, lb=lb, queries=_lang_queries(L, nq, rs), gen_n=32, lab="lang", L=L,
                        changed=list(range(8)), cap=False))
    return out


def topic_pool():
    rows = sib_all("en")
    pool = {c: [] for c in CATNAMES}
    for k in sorted(rows):
        c, t = rows[k]
        if c in pool and 40 <= len(t) <= 230 and not TOPIC_STEMS.search(t):
            pool[c].append(t)
    rr = np.random.default_rng([SEED0, 60])
    return {c: [pool[c][i] for i in rr.permutation(len(pool[c]))] for c in pool}


_TP = {}


def topic_plan():
    pool = topic_pool()
    ptr = {c: 0 for c in CATNAMES}
    rr = np.random.default_rng([SEED0, 61])
    pairs = [(a, b) for a in CATNAMES for b in CATNAMES if a != b]
    plan = {}
    for split in ("pilot", "d1", "d2"):
        ns = SPLITS[split][0]
        sel = [pairs[int(i)] for i in rr.permutation(len(pairs))[: ns // 2]]
        lst = []
        for (a, b) in sel:
            for _ in range(2):                                   # the pair's two sources share (a, b), different sentences
                sa = pool[a][ptr[a]: ptr[a] + 3]; ptr[a] += 3
                sb = pool[b][ptr[b]: ptr[b] + 3]; ptr[b] += 3
                lst.append((a, b, sa, sb))
        plan[split] = lst
    for c in CATNAMES:
        assert ptr[c] <= len(pool[c]), (c, ptr[c], len(pool[c]))
    return plan


def topic_prefix(demos=True):
    s = "Name the topic of each text.\n\n"
    if demos:
        for t, lab, cue in TOPIC_DEMOS:
            s += f"Text: {t}\n{TOPIC_CUES[cue]} {lab}\n\n"
    return s


def gen_topic_S(split, v, ns, nq):
    if "plan" not in _TP:
        _TP["plan"] = topic_plan()
    plan = _TP["plan"][split]
    out = []
    for s in range(ns):
        a, b, sa, sb = plan[s]
        qs = [_q("\n" + TOPIC_CUES[j % 4], "Which topic is the text about? Answer with one word.", TOPIC_CUES[j % 4], TOPIC_STRS[a], TOPIC_STRS[b], TOPIC_LAB[a], TOPIC_LAB[b],
                 pa=TOPIC_STRS[a][0].strip(), pb=TOPIC_STRS[b][0].strip(), kind="item") for j in range(nq)]
        la = ["Text: " + sa[0]] + sa[1:]
        lb = ["Text: " + sb[0]] + sb[1:]
        Pc = "Name the topic of the text." + ("\n\n" if v == 0 else " Examples:\n" + "".join(f"Text: {t}\nTopic: {lab}\n" for t, lab, _ in TOPIC_DEMOS) + "\nNow the text:\n")
        out.append(dict(P=topic_prefix(), Pc=Pc if v == 1 else Pc, la=la, lb=lb, queries=qs, gen_n=8, lab="words", cats=(a, b), changed=list(range(3)), cap=False))
    return out


# ------------------------------------------------------------------------------------------------------------------ edge types
_SE = {}


def sent_plan():
    """deterministic disjoint assignment of (product, two sentence indices) to sources of pilot / d1 / d2 (shared by sent_old and sent_new)."""
    import itertools
    combos = [(p_, i, j) for p_ in range(len(PRODUCTS)) for i, j in itertools.combinations(range(len(SENT_POS)), 2)]
    rr = np.random.default_rng([SEED0, 80])
    perm = [combos[int(k)] for k in rr.permutation(len(combos))]
    plan, o = {}, 0
    for split in ("pilot", "d1", "d2"):
        n = SPLITS[split][0]
        plan[split] = perm[o:o + n]
        o += n
    return plan


def gen_sent_edge(typ, split, v, ns, nq):
    if "p" not in _SE:
        _SE["p"] = sent_plan()
    out = []
    for s in range(ns):
        pi, i1, i2 = _SE["p"][split][s]
        prod = PRODUCTS[pi]
        idx = [i1, i2]
        intro = f"I bought the {prod} last month."
        xa = intro + " " + " ".join(SENT_NEG[i] for i in idx)
        xb = intro + " " + " ".join(SENT_POS[i] for i in idx)
        if typ == "sent_new":
            qs = _sent_queries(prod, nq)
        else:
            qs = [_q("\n\n" + SENT_Q_OLD[j % 4][0].format(product=prod), SENT_Q_OLD[j % 4][0].format(product=prod), "", SENT_A_OLD, SENT_B_OLD, SENT_LA, SENT_LB,
                     pa="negative", pb="positive", kind="item") for j in range(nq)]
        out.append(dict(P="Customer reviews.\n\n", Pc="Customer reviews.\n\n", la=[xa], lb=[xb], queries=qs, gen_n=8, lab="words", changed=[0], cap=False))
    return out


def gen_instr(split, v, ns, nq):
    r = rng_for("instr", split, 2)
    perm = np.random.default_rng([SEED0, 70]).permutation(len(INSTR_WORD))
    base = {"pilot": 0, "d1": 8, "d2": 32}[split]
    out = []
    for s, (k, pos) in enumerate(_pairs(ns)):
        L = "fr" if k % 2 == 0 else "de"
        w = INSTR_WORD[int(perm[(base + s) % len(perm)])]
        qs_i = [int(x) for x in r.choice(len(QUESTIONS), size=nq, replace=False)]
        qs = [_q(f"\n\nUser: {QUESTIONS[i]}\nAssistant:", QUESTIONS[i], "", None, None, cls_a=L, cls_b="en", kind="class") for i in qs_i]
        out.append(dict(P=INSTR_P, Pc="", la=[w.format(L=LNAME[L])], lb=[w.format(L=LNAME["en"])], queries=qs, gen_n=24, lab="lang", L=L, changed=[0], cap=False))
    return out


GEN = dict(fact_L=gen_fact_L, format_L=gen_format_L, name_S=gen_name_S, format_S=gen_format_S, sent_L=gen_sent_L, lang_L=gen_lang_L, lang_S=gen_lang_S, topic_S=gen_topic_S,
           sent_old=lambda *a: gen_sent_edge("sent_old", *a), sent_new=lambda *a: gen_sent_edge("sent_new", *a), instr=gen_instr)


def sources(typ, split, v=0, ns=None, nq=None):
    n0, q0 = SPLITS[split]
    srcs = GEN[typ](split, v, ns or n0, nq or q0)
    for i, s in enumerate(srcs):
        s["Xa"], s["Xb"] = "\n".join(s["la"]), "\n".join(s["lb"])
        s["id"] = f"{typ}.{split}.v{v}.{i}"
        s["type"] = typ
        assert s["Xa"] != s["Xb"]
        assert len(s["la"]) == len(s["lb"])
    return srcs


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


def selftest(types=None):
    out = {}
    for t in types or TYPES:
        for sp in SPLITS:
            for v in range(NV[t]):
                srcs = sources(t, sp, v)
                assert len(srcs) == SPLITS[sp][0], (t, sp)
                for s in srcs:
                    assert len(s["queries"]) == SPLITS[sp][1]
        out[t] = "ok"
    for t in types or TYPES:                                               # disjoint draws: no source text shared between splits (same type)
        seen = {}
        for sp in SPLITS:
            for s in sources(t, sp, 0):
                for x in (s["Xa"], s["Xb"]):
                    assert x not in seen or seen[x] == sp, (t, sp, x[:60])
                    seen[x] = sp
    return out


if __name__ == "__main__":
    print(selftest())
