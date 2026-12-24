"""Pure-text labellers for wave 29 (no model, no torch).
lang_label: REIMPLEMENTED verbatim (same three function-word sets, same regex, same min_hits=2 / strict-maximum rule) from hybridmem/qwen_state.py
(the frozen Y2/Z3 labeller that hybridmem.state_swap re-exports); the test `test_lang_label_matches_frozen` compares both on a battery when hybridmem.qwen_state is importable
(it imports torch, so the test is skipped on a machine without it).  Run: python hybridmem/labelers.py"""
from hybridmem import paths
import re

FR = set("le la les un une des et est sont de du pour dans que qui il elle nous vous ils je pas sur avec ce cette ses au aux "
         "très être avoir faire comme mais ou où votre vos notre nos leur leurs ces peut peuvent plus sans chez".split())
EN = set("the an and is are of to in that it for with this by be was you they we your their our from have has can will not "
         "or but which what how more without".split())
DE = set("der die das und ist sind nicht ein eine einen von zu mit für auf auch sich dem den im ich sie es wir ihr wie oder aber "
         "wenn kann können wird werden bei nach über sehr noch nur als aus zum zur am hat haben dass".split())
LEX = {"fr": FR, "en": EN, "de": DE}


def _words(t):
    return re.findall(r"[a-zàâçéèêëîïôûùüÿœäöß]+", t.lower())


def lang_label(text, min_hits=2):
    """'fr' / 'en' / 'de' = language whose function-word count is >= min_hits and strictly the largest, else 'other'."""
    w = _words(text)
    c = {k: sum(x in v for x in w) for k, v in LEX.items()}
    best = max(c, key=c.get)
    others = sorted(v for k, v in c.items() if k != best)
    return best if c[best] >= min_hits and c[best] > others[-1] else "other"


# ---- persona: marker lexicons (whole words / short phrases, lower case).  'other' if best < min_hits or tie.
PIRATE = ["arr", "arrr", "argh", "matey", "mateys", "ahoy", "ye", "yer", "aye", "avast", "me hearties", "hearties", "landlubber", "landlubbers", "shiver me timbers",
          "blimey", "plunder", "booty", "doubloons", "buccaneer", "scallywag", "swab", "me lads", "ahoy", "seas", "ship", "treasure", "cap'n", "captain"]
SURFER = ["dude", "bro", "gnarly", "stoked", "rad", "totally", "radical", "stoked", "tubular", "cowabunga", "wave", "waves", "shred", "hang ten", "chill", "mellow",
          "bodacious", "epic", "righteous", "no worries", "surf", "surfing", "vibes", "sick"]
PERSONA = {"pirate": PIRATE, "surfer": SURFER}


def _count(text, markers):
    t = " " + " ".join(_words(text.replace("'", "'"))) + " "
    t2 = text.lower()
    n = 0
    for m in set(markers):
        if " " in m or "'" in m:
            n += len(re.findall(r"(?<![a-z])" + re.escape(m) + r"(?![a-z])", t2))
        else:
            n += t.count(f" {m} ")
    return n


def persona_label(text, min_hits=2):
    """'pirate' / 'surfer' = marker count >= min_hits and strictly larger than the other persona's, else 'other'.
    Markers are whole words (see PIRATE / SURFER); generic words such as 'ship', 'captain', 'wave', 'epic' count, so use min_hits >= 2."""
    c = {k: _count(text, v) for k, v in PERSONA.items()}
    best = max(c, key=c.get)
    other = min(c.values())
    return best if c[best] >= min_hits and c[best] > other else "other"


# ---- format
_BUL = re.compile(r"^\s*(?:[-*•–]\s+|\d{1,2}[.)]\s+)\S")


def format_label(text, min_bullets=2):
    """'bullets' = at least min_bullets lines that start with -, *, •, – or 'N.' / 'N)'.
    'paragraph' = non-empty, no bullet line, no line break inside the stripped text (single block of prose).
    'other' = anything else (e.g. several paragraphs, one bullet only, empty)."""
    s = text.strip()
    if not s:
        return "other"
    lines = s.split("\n")
    nb = sum(bool(_BUL.match(l)) for l in lines)
    if nb >= min_bullets:
        return "bullets"
    if nb == 0 and len(lines) == 1:
        return "paragraph"
    return "other"


def content_correct(text, answer, distractors=()):
    """True iff the reply contains `answer` (case-insensitive, bounded by non-alphanumerics) and none of `distractors`."""
    def has(x):
        return re.search(r"(?<![A-Za-z0-9])" + re.escape(x.lower()) + r"(?![A-Za-z0-9])", text.lower()) is not None
    return has(answer) and not any(has(d) for d in distractors)


# ------------------------------------------------------------------------------------------------ tests
def _tests():
    assert lang_label("The sky is blue because of the way light is scattered in the air.") == "en"
    assert lang_label("Le ciel est bleu parce que la lumière est diffusée dans les couches de l'air.") == "fr"
    assert lang_label("Der Himmel ist blau, weil das Licht in der Luft gestreut wird und nicht absorbiert.") == "de"
    assert lang_label("Ma saison préférée est l'automne.") == "other"          # one function word (known Z3 behaviour: short replies -> other)
    assert lang_label("") == "other" and lang_label("12345 !!") == "other"
    assert lang_label("the le der") == "other"                                   # three-way tie, one hit each
    assert persona_label("Arr, matey! Ye be sailin' the seas for treasure, aye.") == "pirate"
    assert persona_label("Dude, that wave was totally gnarly, I'm so stoked, bro!") == "surfer"
    assert persona_label("Vaccines train the immune system to recognise a pathogen.") == "other"
    assert persona_label("The captain waved.") == "other"                      # one marker only
    assert persona_label("") == "other"
    assert format_label("- Water cools.\n- Air warms.\n- Light scatters.") == "bullets"
    assert format_label("1. Mix the flour.\n2. Add water.") == "bullets"
    assert format_label("• First point\n• Second point") == "bullets"
    assert format_label("Water cools slowly because it has a high heat capacity, and air warms quickly.") == "paragraph"
    assert format_label("A first paragraph.\n\nA second paragraph.") == "other"
    assert format_label("- only one bullet") == "other"
    assert format_label("Intro line:\n- one\n- two") == "bullets"
    assert format_label("   ") == "other"
    assert format_label("A well-known fact - to some - is that 2.5 is not a list.") == "paragraph"
    assert content_correct("The code is K47B.", "K47B")
    assert content_correct("the code is k47b", "K47B")
    assert not content_correct("The code is K47BX.", "K47B")                  # bounded
    assert not content_correct("Anya said it, not Boris.", "Anya", ["Boris"])   # distractor present
    assert content_correct("It was Anya.", "Anya", ["Boris"])
    assert not content_correct("", "Anya")
    # frozen-labeller identity: exec only the FR/EN/DE/LEX/_words/lang_label nodes of hybridmem/qwen_state.py (the module itself needs torch)
    import ast, json, re as _re
    from pathlib import Path
    src = Path(__file__).resolve().parent / "qwen_state.py"
    if src.exists():
        tree = ast.parse(src.read_text())
        keep = [n for n in tree.body if (isinstance(n, ast.Assign) and getattr(n.targets[0], "id", "") in ("FR", "EN", "DE", "LEX"))
                or (isinstance(n, ast.FunctionDef) and n.name in ("_words", "lang_label"))]
        ns = {"re": _re}
        exec(compile(ast.Module(body=keep, type_ignores=[]), str(src), "exec"), ns)
        qs = [c["text"] for c in json.load(open(paths.DATA / "shared_prompts" / "contexts.json"))["contexts"]]
        bat = qs + ["Le chat est sur la table et il dort.", "Der Hund ist nicht hier, aber wir sind es.", "Ma saison préférée est l'automne.", ""]
        assert (FR, EN, DE) == (ns["FR"], ns["EN"], ns["DE"])
        assert all(lang_label(t) == ns["lang_label"](t) for t in bat)
        print("frozen Y2 lang_label identical on", len(bat), "texts")
    print("all labeler tests passed")


if __name__ == "__main__":
    _tests()
