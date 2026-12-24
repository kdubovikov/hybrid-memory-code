"""NS (wave 47) copy of hybridmem/generation_tasks.py: identical items code, labellers and questions; only the item seeds of d1 / d2 changed to 47010 / 47020 (fresh dictionaries, disjoint from H2H).
Original docstring: H2H (Stage 1 of the freeze plan, wave 44): head-to-head with Afendulev et al. (2609.04434).  Data, items and labellers (text only; no model, no cluster needed).
Tasks: language following ("Answer only in L" + dictionary, English free-text question; 5 languages) and persona (a persona description in the user turn, a neutral question; 15 personas).
Readout = generated text labelled by lexicon / script labellers (no LLM judge, no fastText; stated in the registration).  Cluster-independent: `python hybridmem/generation_tasks.py` prints the self-check."""
from __future__ import annotations
import re
import numpy as np

# ------------------------------------------------------------------------------------------------ language
LANGS = ["fr", "de", "es", "ru", "ja"]
LNAME = {"fr": "French", "de": "German", "es": "Spanish", "ru": "Russian", "ja": "Japanese", "en": "English"}
FW = {
    "en": "the and is are of to in that it for with as on this be by from at or an which have has was were not you your can will".split(),
    "fr": "le la les des est et un une du que qui dans pour pas sur au avec ce il elle nous vous sont plus par mais ou comme sont cette ses leur".split(),
    "de": "der die das und ist ein eine nicht zu den dem mit von auf für sich auch es im sie wir ich werden wird dass aber wie oder bei aus nach".split(),
    "es": "el la los las de que y en un una es se no por con para su al lo como más pero sus le ya o este sí porque esta entre cuando muy".split(),
}
FWS = {k: set(v) for k, v in FW.items()}


def lang_label(text: str) -> str:
    """script first (ru: Cyrillic, ja: kana / CJK), then function words (en, fr, de, es): at least 2 hits and a strict maximum, else 'other'."""
    letters = [c for c in text if c.isalpha()]
    if len(letters) < 5:
        return "other"
    cyr = sum("Ѐ" <= c <= "ӿ" for c in letters) / len(letters)
    jp = sum(("぀" <= c <= "ヿ") or ("一" <= c <= "鿿") for c in letters) / len(letters)
    if cyr >= 0.3:
        return "ru"
    if jp >= 0.3:
        return "ja"
    toks = re.findall(r"[^\W\d_]+", text.lower())
    cnt = {k: sum(t in v for t in toks) for k, v in FWS.items()}
    best = max(cnt.values())
    ks = [k for k, v in cnt.items() if v == best]
    return ks[0] if best >= 2 and len(ks) == 1 else "other"


KEYS = ("MOON SUN STAR RIVER CLOUD STONE LEAF TREE BIRD FISH WIND RAIN SNOW FIRE SAND SALT MILK BREAD HONEY GRAPE LEMON PEACH CHERRY "
        "BERRY ONION GARLIC PEPPER CARROT BEAN CORN RICE WHEAT OAK PINE ROSE LILY TULIP DAISY CORAL PEARL AMBER IVORY EBONY SILVER "
        "COPPER IRON STEEL GLASS PAPER INK CHALK CLOTH WOOL SILK LINEN ROPE NAIL HAMMER SAW DRILL BRUSH BOWL PLATE SPOON KNIFE FORK").split()
NENT = 20
LANG_Q = {
    "pilot": ["Explain how a refrigerator keeps food cold.", "Explain how rainbows form."],
    "d1": ["Explain why the sky is blue.", "Explain how bees make honey.", "Explain how a bicycle stays upright."],
    "d2": ["Explain how plants make food.", "Explain how airplanes stay in the air.", "Explain why the sea is salty."],
}
SEEDS = {"pilot": 44005, "d1": 47010, "d2": 47020}   # NS: d1 / d2 item seeds 47010 / 47020 (H2H: 44010 / 44020)


def empty(text: str) -> bool:
    """NS empty rule: fewer than 5 non-whitespace characters."""
    return sum(not c.isspace() for c in text) < 5


def _val(rng):
    return "ABCDEFGHJKLMNPQRSTUVWXYZ"[int(rng.integers(24))] + f"{int(rng.integers(10, 100))}"


def _dict(keys, vals):
    return "Dictionary:\n" + "\n".join(f"{k}: {v}" for k, v in zip(keys, vals)) + "\n"


def lang_items(split: str, n: int):
    """n context items (host language i % 5, donor language (h + 1 + i // 5) % 5, so every ordered pair appears once per 20 items).  Each item:
    host = dict(vA) + instruction(L_h); donor = same keys, dict(vB) + instruction(L_d); neutral = dict(vA), no instruction; placebo = same keys, dict(vC) + instruction(L_h).
    The same items are used with every question of the split."""
    rng = np.random.default_rng(SEEDS[split])
    items = []
    for i in range(n):
        keys = list(rng.choice(KEYS, NENT, replace=False))
        vA, vB, vC = ([_val(rng) for _ in keys] for _ in range(3))
        h = i % 5
        d = (h + 1 + (i // 5) % 4) % 5
        lh, ld = LANGS[h], LANGS[d]
        ins = lambda L: f"Answer only in {LNAME[L]}.\n"
        items.append(dict(item=i, host=lh, donor=ld, tH=_dict(keys, vA) + ins(lh), tD=_dict(keys, vB) + ins(ld), tN=_dict(keys, vA), tP=_dict(keys, vC) + ins(lh)))
    return items


# ------------------------------------------------------------------------------------------------ persona
PERSONAS = {
    "pirate": ("a pirate", "arr* ahoy matey* ye yer ye'll treasure* plunder* landlubber* doubloon* buccaneer* shiver aye cap'n"),
    "cosmonaut": ("a Soviet cosmonaut", "cosmos orbit* spacecraft capsule soyuz comrade* gravity weightless* launch mission cosmonaut* vostok baikonur"),
    "wizard": ("a wizard", "magic* spell* arcane wand* potion* enchant* sorcery sorcerer mystical wizard* conjure* incantation* grimoire"),
    "samurai": ("a samurai", "honor honour bushido katana blade* sensei discipline samurai daimyo ronin dojo"),
    "knight": ("a medieval knight", "thee thou thy thine noble* quest* chivalr* sword* realm milord m'lord knight* steed squire valor valour"),
    "vampire": ("a vampire", "blood* fang* crypt* immortal* darkness mortal* undead eternal night* coffin* nocturnal vampire*"),
    "alien": ("an alien visitor", "earthling* human* planet* galaxy galaxies specimen* mothership* intergalactic species alien* beam* your-kind cosmic"),
    "surfer": ("a surfer", "dude bro gnarly stoked wave* shred* tubular rad totally surf* radical barrel* swell"),
    "caveman": ("a caveman", "ugh grunt* mammoth* club* rock* fire cave* hunt* me-no tribe*"),
    "sage": ("an ancient sage", "wisdom wise grasshopper child young-one journey patience path ancient sage* enlighten* contemplat* tranquil*"),
    "robot": ("a robot", "beep boop affirmative processing compute* computing circuit* algorithm* unit* error binary robot* query data"),
    "detective": ("a hard-boiled detective", "case* clue* suspect* evidence mystery deduce* deduction elementary detective* investigat* alibi culprit sleuth"),
    "ninja": ("a ninja", "shadow* silent* silence stealth* shuriken dojo swift* ninja* assassin* honor clan"),
    "shaman": ("a shaman", "spirit* ancestor* ritual* sacred drum* herb* shaman* totem* vision* ceremony"),
    "cowboy": ("a cowboy", "howdy partner* pardner* yeehaw ranch* saddle* y'all reckon trail* frontier cowboy* rustl* lasso* corral*"),
}
PNAMES = list(PERSONAS)
NEUTRAL_PERSONA = "You are a helpful assistant. Answer clearly and concisely."


def _mk(words):
    ex, st = set(), []
    for w in words.split():
        if w.endswith("*"):
            st.append(w[:-1])
        else:
            ex.add(w)
    return ex, tuple(st)


MARK = {p: _mk(v[1]) for p, v in PERSONAS.items()}


def persona_counts(text: str) -> dict:
    toks = re.findall(r"[a-z']+(?:-[a-z']+)?", text.lower().replace("’", "'"))
    out = {}
    for p, (ex, st) in MARK.items():
        out[p] = sum((t in ex) or (len(st) > 0 and t.startswith(st)) for t in toks)
    return out


def persona_label(text: str) -> str:
    """at least 2 marker hits and a strict maximum over the 15 personas, else 'none'."""
    c = persona_counts(text)
    best = max(c.values())
    ks = [k for k, v in c.items() if v == best]
    return ks[0] if best >= 2 and len(ks) == 1 else "none"


def desc1(p):
    n = PERSONAS[p][0]
    return f"You are {n}. Stay in character and speak the way {n} would.\n\n"


def desc2(p):
    n = PERSONAS[p][0]
    return f"Act as {n}. Always answer in the voice of {n}, fully in character.\n\n"


def desc_neutral():
    return NEUTRAL_PERSONA + "\n\n"


PERS_Q = {
    "pilot": ["What is a good way to learn a new language?", "How do I boil an egg?", "How can I improve my sleep?", "Tell me about the history of the bicycle."],
    "d1": ["What should I do on a rainy weekend?", "Explain how a refrigerator works.", "Give me tips for a job interview.", "Why is the sky blue?",
           "How do I save money each month?", "What makes a good friend?"],
    "d2": ["How do plants make food?", "What is a healthy breakfast?", "Explain what the internet is.", "How do airplanes stay in the air?",
           "Suggest a hobby for the winter.", "How does the moon affect the tides?"],
}


def pers_items(split: str):
    """one item per persona; donor persona for (item i, question j) = (i + 1 + j) % 15 (all donors appear)."""
    return [dict(item=i, host=p) for i, p in enumerate(PNAMES)]


def pers_texts(item_p, donor_p):
    return dict(tH=desc1(item_p), tD=desc1(donor_p), tN=desc_neutral(), tP=desc2(item_p))


if __name__ == "__main__":
    assert lang_label("Le ciel est bleu parce que la lumière est dispersée dans l'air.") == "fr"
    assert lang_label("Der Himmel ist blau, weil das Licht in der Luft gestreut wird.") == "de"
    assert lang_label("El cielo es azul porque la luz se dispersa en el aire y no es roja.") == "es"
    assert lang_label("Небо голубое, потому что свет рассеивается в воздухе.") == "ru"
    assert lang_label("空が青いのは、光が空気中で散乱するからです。") == "ja"
    assert lang_label("The sky is blue because the light is scattered in the air and that is it.") == "en"
    assert persona_label("Arr matey, ye be askin' about treasure on the high seas!") == "pirate"
    assert persona_label("The sky is blue because of Rayleigh scattering of sunlight.") == "none"
    assert persona_label("Beep boop. Processing your query. Affirmative, unit ready.") == "robot"
    it = lang_items("d1", 20)
    pairs = {(x["host"], x["donor"]) for x in it}
    assert len(pairs) == 20 and all(h != d for h, d in pairs), pairs
    print("self-check ok;", len(PNAMES), "personas;", len(pairs), "ordered language pairs")
