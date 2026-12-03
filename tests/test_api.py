import importlib.util

import pytest

from eghr import Recoverer, recover
from eghr.metrics import english_terms, segment_f1, term_f1

RAW = "ونوع معين من الابليكيشن"
TRANSLATION = "one operating system and a specific type of application"
HAS_SAFE_DEPS = all(importlib.util.find_spec(m) for m in ("torch", "transformers", "huggingface_hub"))


@pytest.mark.parametrize("variant", ["lean", "full"])
def test_lean_full_recover_and_keep_article(variant):
    r = recover(RAW, TRANSLATION, variant=variant)
    assert r.text == "ونوع معين من الapplication"
    assert r.added_terms == ["application"]


def test_safe_without_camelbert():
    r = Recoverer("safe", use_camelbert=False)(RAW, TRANSLATION)
    assert r.text == "ونوع معين من ال application"
    assert r.edits and r.edits[0]["english"] == "application" and r.edits[0]["prefixes"] == ["ال"]


@pytest.mark.camelbert
@pytest.mark.skipif(not HAS_SAFE_DEPS, reason="needs pip install 'eghr[safe]'")
def test_safe_published_configuration():
    r = recover("هنعمل ديبلوي للابليكيشن على السيرفر", "We will deploy the application on the server.")
    assert r.added_terms == ["application", "deploy", "server"]


@pytest.mark.parametrize("variant", ["lean", "full"])
def test_arabic_word_is_not_replaced(variant):
    # "course" in the translation must not turn the Arabic word for "course" into Latin script.
    r = recover("انا رحت الدورة امبارح", "I went to the course yesterday.", variant=variant)
    assert r.text == "انا رحت الدورة امبارح" and r.added_terms == []


def test_no_translation_is_passthrough():
    r = recover(RAW, "", variant="lean")
    assert r.text == RAW and r.passthrough


def test_unknown_variant():
    with pytest.raises(ValueError):
        Recoverer("turbo")


def test_metric_definition():
    assert english_terms("ونوع من الapplication و Docker") == {"application", "docker"}
    assert segment_f1(set(), set()) == 1.0
    assert segment_f1({"a"}, set()) == 0.0
    mean, scores = term_f1(["الapplication", "نص عربي"], [{"application"}, set()])
    assert scores == [1.0, 1.0] and mean == 1.0
