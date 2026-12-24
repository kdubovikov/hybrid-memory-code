"""The reply scorers, exactly as documented in the README ("Scoring rules")."""
import pytest

from hybridmem import generation_tasks as gen
from hybridmem import labelers
from experiments.open_weight.retrieval_and_persona.prompts import copy_label


def test_section5_language_label():
    assert gen.lang_label("Le chat est sur la table et il dort dans la maison.") == "fr"
    assert gen.lang_label("Der Hund ist nicht in dem Haus, und die Katze auch nicht.") == "de"
    assert gen.lang_label("El perro es grande y la casa de los niños es pequeña.") == "es"
    assert gen.lang_label("The dog is in the house and the cat is with it.") == "en"
    assert gen.lang_label("Привет, как дела? Всё хорошо.") == "ru"
    assert gen.lang_label("これは日本語の文章です。") == "ja"
    assert gen.lang_label("ok") == "other"                        # fewer than five letters
    assert gen.lang_label("Paris Berlin Madrid Rome") == "other"  # no function word: fewer than two hits


def test_section5_language_label_needs_strict_maximum():
    # one French and one English function word each, twice: a tie is 'other'
    assert gen.lang_label("le the le the") == "other"


def test_rebuild_language_label_fr_en_de():
    assert labelers.lang_label("Le chat est sur la table et il dort.") == "fr"
    assert labelers.lang_label("Der Hund ist nicht in dem Haus.") == "de"
    assert labelers.lang_label("Bonjour") == "other"


def test_retrieval_is_a_case_insensitive_substring_match():
    assert copy_label("The value is a57.", "A57", "B12") == "H"
    assert copy_label("B12", "A57", "B12") == "D"
    assert copy_label("A57 or B12", "A57", "B12") == "both"
    assert copy_label("no idea", "A57", "B12") == "none"
    # documented consequence of the substring rule: a longer token containing the value counts
    assert copy_label("K420", "K42", "Q17") == "H"


def test_secret_code_and_exact_key():
    sc = pytest.importorskip("secret_code_prompts")
    rp = pytest.importorskip("rebuild_prompts")
    assert sc.code_in("The code is d 48 21.", "D4821")
    assert not sc.code_in("The code is D-48-21.", "D4821")
    assert sc.code_in_loose("The code is D-48-21.", "D4821")
    assert rp.key_ok(" `AMBER`. ", "AMBER") and not rp.key_ok("AMBER STONE", "AMBER")


def test_empty_reply_rule():
    # the rule used for the empty-reply rates (audits/audit_generation_patching.py)
    is_empty = lambda t: len(t.strip()) < 5
    assert is_empty("  ab \n") and not is_empty("hello")


def test_duplicated_labeller_matches_original():
    """hybridmem.labelers.lang_label is a verbatim copy of the labeller in hybridmem.qwen_state (which needs torch)."""
    qs = pytest.importorskip("hybridmem.qwen_state")
    battery = ["Le chat est sur la table.", "Der Hund ist nicht hier.", "The cat is here.", "le the", "", "et und and"]
    assert [labelers.lang_label(t) for t in battery] == [qs.lang_label(t) for t in battery]
