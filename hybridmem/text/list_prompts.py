"""ZF6 prompt builder (text only, no model).  Four conditions: items_un, people_un, items_num, people_num.
Each prompt: dict(cond, task, numbered, theme, items (ordered in context), user (text), twin_user (same items, permuted order), key (matching strings))."""
import re
import numpy as np

THEMES = {
    "workshop": "lathe hammer chisel ladder saw drill anvil clamp wrench mallet file plane bucket funnel ruler vice shovel rope".split(),
    "kitchen": "kettle ladle whisk colander grater teapot skillet mortar spatula tray jar pot knife peeler mug bowl apron toaster sieve".split(),
    "garden": "trowel rake hose pot basket spade bench lantern wheelbarrow sprinkler shears fence gate bucket scarecrow trellis birdbath swing hammock".split(),
    "classroom": "globe map chalk desk clock poster eraser stapler easel compass bookcase microscope abacus calendar ruler pencil notebook blackboard lamp".split(),
    "attic": "trunk mirror violin quilt lamp rocker candle chest doll radio suitcase telescope painting rug barrel clock globe hat album".split(),
    "harbor": "anchor buoy net crate barrel sail oar lantern compass rope boat paddle winch mast flag bell cart ladder float".split(),
}
FRAMES = ["There is {a} {x} by the door.", "Someone left {a} {x} on the table.", "On the shelf you can see {a} {x}.",
          "Near the window sits {a} {x}.", "In the corner stands {a} {x}.", "Behind the counter lies {a} {x}."]
NAMES = ("Priya Marcus Elena Tobias Yuki Carlos Ingrid Omar Fatima Lukas Sofia Ravi Hannah Diego Mei Anders Zainab Felix Nadia Jonas Amara Viktor "
         "Leila Bruno Chloe Samir Greta Kofi Isabel Teodor").split()
JOBS = "baker pilot teacher plumber nurse farmer painter carpenter chemist sailor tailor dentist florist mechanic librarian".split()
CITIES = "Lisbon Oslo Cairo Lima Hanoi Dublin Nairobi Prague Quito Seoul Vienna Riga Tunis Bogota Zagreb".split()
UN_ITEMS = ("List the 10 items mentioned in the text above, in the order in which they appear, one per line, "
            "without numbers or bullets, and no other text.")
NUM_ITEMS = ("List the 10 items mentioned in the text above, in the order in which they appear, one per line, "
             "numbered 1. to 10., and no other text.")
UN_PEOPLE = ("Write one short sentence (at most 12 words) about each of these 8 people, in the order given, one sentence per line, "
             "without numbers or bullets, and no other text.")
NUM_PEOPLE = ("Write one short sentence (at most 12 words) about each of these 8 people, in the order given, one sentence per line, "
              "numbered 1. to 8., and no other text.")


def art(w):
    return "an" if w[0] in "aeiou" else "a"


def item_ctx(items, fr_off):
    return " ".join(FRAMES[(i + fr_off) % len(FRAMES)].format(a=art(x), x=x) for i, x in enumerate(items))


def people_ctx(ppl):
    return " ".join(f"{n} is {art(j)} {j} from {c}." for n, j, c in ppl)


def match_re(k):
    return re.compile(r"\b" + re.escape(k.lower()) + r"s?\b")


def build(cond, n, seed, tok_len=None):
    """tok_len(text)->int used to force the twin to have the same token length (so original/sibling/twin replies can be sampled as one batch)."""
    rng = np.random.default_rng(seed)
    task = "items" if cond.startswith("items") else "people"
    numbered = cond.endswith("num")
    out, seen = [], set()
    themes = list(THEMES)
    while len(out) < n:
        i = len(out)
        if task == "items":
            theme = themes[i % len(themes)]
            items = [str(x) for x in rng.choice(THEMES[theme], 10, replace=False)]
            fr = int(rng.integers(0, len(FRAMES)))
            instr = NUM_ITEMS if numbered else UN_ITEMS
            mk = lambda it: f"{item_ctx(it, fr)}\n\n{instr}"
            keys = items
        else:
            theme = "people"
            nm = [str(x) for x in rng.choice(NAMES, 8, replace=False)]
            ppl = [(x, str(rng.choice(JOBS)), str(rng.choice(CITIES))) for x in nm]
            instr = NUM_PEOPLE if numbered else UN_PEOPLE
            mk = lambda pp: f"{people_ctx(pp)}\n\n{instr}"
            items, keys = ppl, nm
        key = tuple(keys)
        if key in seen:
            continue
        seen.add(key)
        user = mk(items)
        tw = None
        for _ in range(200):
            perm = rng.permutation(len(items))
            if all(perm[j] != j for j in range(5)):
                cand = [items[j] for j in perm]
                u = mk(cand)
                if tok_len is None or tok_len(u) == tok_len(user):
                    tw = (cand, u)
                    break
        if tw is None:
            seen.discard(key)
            continue
        tkeys = [c if task == "items" else c[0] for c in tw[0]]
        out.append(dict(cond=cond, task=task, numbered=numbered, theme=theme, keys=keys, user=user, twin_keys=tkeys, twin_user=tw[1]))
    return out
