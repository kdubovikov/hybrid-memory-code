"""pub28 Z5 library: box tracking (0/1/2-hop moves) and counterfactual-context-vs-prior prompts, model loading, scoring.  Cluster only for models.
Pure-python prompt builders are tokenizer-parameterised so they can be unit-tested with any tokenizer.  Seeds >= 28500."""
from __future__ import annotations
import math, sys
import numpy as np

OBJECTS = ("apple pen cup book key coin ring stone shell lamp rope drum bell brush cake chair clock cloud crown fork glove hammer "
           "horse jar kite knife ladder lemon letter mirror needle nest orange paper pearl pencil plate pipe rock sandwich scarf "
           "spoon stamp sword table tent towel train truck violin wallet watch whistle wheel window wire").split()
LETTERS = list("ABCDEFGHJKLMNPRSTVWXYZ")

# ---------------------------------------------------------------- counterfactual facts: (relation, subject, true answer)
CAP = ("France Paris;Italy Rome;Spain Madrid;Germany Berlin;Japan Tokyo;Egypt Cairo;Russia Moscow;China Beijing;India Delhi;Canada Ottawa;"
       "Greece Athens;Norway Oslo;Sweden Stockholm;Poland Warsaw;Austria Vienna;Portugal Lisbon;Ireland Dublin;Turkey Ankara;Cuba Havana;"
       "Peru Lima;Chile Santiago;Kenya Nairobi;Iran Tehran;Iraq Baghdad;Hungary Budapest;Finland Helsinki;Denmark Copenhagen;Thailand Bangkok;"
       "Vietnam Hanoi;Argentina Buenos;Mexico Mexico;Ukraine Kyiv;Belgium Brussels;Switzerland Bern;Morocco Rabat;Nepal Kathmandu;"
       "Jordan Amman;Syria Damascus;Latvia Riga;Estonia Tallinn;Serbia Belgrade;Croatia Zagreb;Romania Bucharest;Bulgaria Sofia;Cyprus Nicosia;"
       "Iceland Reykjavik;Qatar Doha;Libya Tripoli").split(";")
LANG = ("Brazil Portuguese;Spain Spanish;France French;Germany German;Italy Italian;Russia Russian;Japan Japanese;China Chinese;"
        "Greece Greek;Poland Polish;Turkey Turkish;Sweden Swedish;Iran Persian;Vietnam Vietnamese;Hungary Hungarian;Finland Finnish").split(";")
CAP_DEMO = [("Australia", "Canberra"), ("Kenya", "Nairobi")]
FILLER = [
    "The morning train arrived a few minutes late because of a signal fault near the river.",
    "A small bakery on the corner sells bread, jam and warm cinnamon rolls every weekend.",
    "Several volunteers spent the afternoon painting the old fence behind the community hall.",
    "The committee will meet again next month to review the budget for the new playground.",
    "He folded the map carefully and put it back in the drawer under the kitchen window.",
    "Rain is expected on Thursday, followed by clear skies and a light wind from the west.",
    "The students wrote short essays about their favourite season and read them aloud in class.",
    "A cyclist stopped to repair a flat tyre while a dog watched from the porch of a farmhouse.",
    "The museum added two new rooms last year, one for textiles and one for old musical instruments.",
    "She poured the tea, opened the window, and listened to the sound of the market below.",
    "Workers replaced the lamps along the main road with quieter and brighter ones this spring.",
    "The garden was full of tomatoes, beans and sunflowers by the end of the long summer.",
    "A group of neighbours organised a small concert in the park to raise money for the library.",
    "The ferry leaves the harbour twice a day, except on holidays when the schedule changes.",
    "His grandmother kept a notebook of recipes written in pencil and tied with a green ribbon.",
    "The old clock above the shop has not worked for years, but nobody wants to remove it.",
    "A cold wind swept across the field as the farmers finished loading the last wagon of hay.",
    "The school choir practised for an hour before the doors opened and the audience came in.",
    "Two painters shared a studio above the bookshop and argued cheerfully about colours.",
    "The path through the woods is muddy in autumn, so most people prefer the road near the lake.",
]


def wilson(k, n, z=1.96):
    if n == 0:
        return (float("nan"), float("nan"), float("nan"))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def single_tok_pool(tok, words):
    out = []
    for w in words:
        ids = tok(" " + w, add_special_tokens=False).input_ids
        if len(ids) == 1:
            out.append((w, ids[0]))
    return out


def first_id(tok, word):
    return tok(" " + word, add_special_tokens=False).input_ids[0]


# ---------------------------------------------------------------- task A: boxes
def make_box_item(rng, pool, hop, nf=4, ne=3):
    """7 boxes, 4 filled (distinct objects), 3 empty.  hop 0: one distractor move, query an unmoved filled box;
    hop 1: contents of filled X moved to empty E1, query E1 (answer = X's object); hop 2: X -> E1 then E1 -> E2, query E2."""
    lab = [LETTERS[i] for i in rng.permutation(len(LETTERS))[:nf + ne]]
    objs = [pool[i] for i in rng.permutation(len(pool))[:nf]]
    filled, empty = lab[:nf], lab[nf:]
    order = rng.permutation(nf + ne)
    sents = []
    for i in order:
        b = lab[i]
        sents.append(f"Box {b} has the {objs[i][0]}." if i < nf else f"Box {b} is empty.")
    X = filled[0]
    cont = dict(zip(filled, objs))
    if hop == -1:                                          # no moves at all: plain lookup (Prakash-style control)
        moves = []
        qbox, ans = filled[2], objs[2]
    elif hop == 0:                                           # distractor move (filled -> empty); query a different, unmoved filled box
        moves = [f"The contents of Box {filled[1]} were moved to Box {empty[0]}."]
        qbox, ans = filled[2], objs[2]
    elif hop == 1:
        moves = [f"The contents of Box {X} were moved to Box {empty[0]}."]
        qbox, ans = empty[0], objs[0]
    else:
        moves = [f"The contents of Box {X} were moved to Box {empty[0]}.", f"The contents of Box {empty[0]} were moved to Box {empty[1]}."]
        qbox, ans = empty[1], objs[0]
    text = " ".join(sents + moves)
    return dict(text=text, query=f"Box {qbox} has the", ans=ans[0], ans_id=ans[1], cands=[o[1] for o in objs], hop=hop)


def box_prompt(rng, pool, hop, nshot=3, nf=4, ne=3):
    demo = []
    for k in range(nshot):
        d = make_box_item(rng, pool, [1, 2, 0][k % 3], nf, ne)
        demo.append(d["text"] + " " + d["query"] + " " + d["ans"] + ".")
    it = make_box_item(rng, pool, hop, nf, ne)
    it["prompt"] = "\n\n".join(demo + [it["text"] + " " + it["query"]])
    return it


# ---------------------------------------------------------------- task B: counterfactual context
def facts_all():
    out = []
    for s in CAP:
        c, a = s.split()
        out.append(("cap", c, a, f"The capital of {c} is", f"the capital of {c} is"))
    for s in LANG:
        c, a = s.split()
        out.append(("lang", c, a, f"The main language of {c} is", f"the main language of {c} is"))
    return out


def filler_text(tok, n_tok, rng):
    idx = rng.permutation(len(FILLER))
    ids = []
    k = 0
    while len(ids) < n_tok:
        ids += tok(" " + FILLER[idx[k % len(idx)]], add_special_tokens=False).input_ids
        k += 1
    return tok.decode(ids[:n_tok])


def cf_item(tok, rng, fact, cf, gap, nshot):
    rel, subj, true, q, qlow = fact
    demos = []
    for (c, a) in CAP_DEMO[:nshot]:
        wrong = {"Australia": "Perth", "Kenya": "Lagos"}[c]
        demos.append(f"Text: In this story, the capital of {c} is {wrong}.{filler_text(tok, 32, rng)}\nQuestion: The capital of {c} is{' ' + wrong}.")
    head = "Answer according to the text.\n\n" if nshot == 0 else "Answer according to the text.\n\n"
    text = f"Text: In this story, {qlow} {cf}.{filler_text(tok, gap, rng)}\nQuestion: {q}"
    prompt = head + "\n\n".join(demos + [text])
    return dict(prompt=prompt, cf=cf, true=true, gap=gap)


def prior_prompt(fact):
    rel, subj, true, q, qlow = fact
    return f"Question: {q}"


# ---------------------------------------------------------------- model plumbing (cluster)
def load(name, dtype_name="float32"):
    import torch
    td = getattr(torch, dtype_name)
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if "Qwen3.5" in name:
        tok = AutoTokenizer.from_pretrained(name)
        m = AutoModelForCausalLM.from_pretrained(name, dtype=td)
    else:
        from hybridmem import arch
        r = arch.load(name, td)
        assert r is not None, name
        tok, m = r
    return m.to("cuda").eval(), tok


def last_logits(m, ids):
    import torch
    with torch.no_grad():
        try:
            o = m(input_ids=ids, use_cache=False, logits_to_keep=1)
        except TypeError:
            o = m(input_ids=ids, use_cache=False)
    return o.logits[0, -1].float()
