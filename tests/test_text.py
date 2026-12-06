"""Terms, words, sentences and span matching."""

import pytest

from rag_eval.text import (
    STOPWORDS,
    contains_span,
    count_words,
    normalize,
    sentence_spans,
    stem,
    terms,
    word_spans,
)


@pytest.mark.parametrize("word,want", [
    ("filters", "filter"), ("tablets", "tablet"), ("shots", "shot"), ("glass", "glass"),
    ("bus", "bus"), ("basis", "basis"), ("gas", "gas"), ("is", "is"), ("its", "its"),
    ("beans", "bean"), ("boilers", "boiler"), ("press", "press"), ("status", "status"),
    ("descale", "descale"), ("s", "s"), ("ms", "ms"), ("cups", "cup"), ("units", "unit"),
])
def test_stem(word, want):
    assert stem(word) == want


@pytest.mark.parametrize("text,want", [
    ("How often should I descale?", ["often", "descale"]),
    ("The V2 filters", ["v2", "filter"]),
    ("E09 means the reservoir", ["e09", "mean", "reservoir"]),
    ("9.5 bar", ["9", "5", "bar"]),
    ("", []),
    ("the and of", []),
    ("Backflush, BACKFLUSH; backflush!", ["backflush", "backflush", "backflush"]),
    ("two-cup button", ["two", "cup", "button"]),
    ("don't", ["don", "t"]),
    ("café latte", ["caf", "latte"]),
])
def test_terms(text, want):
    assert terms(text) == want


def test_stopwords_are_lowercase_words():
    assert all(w == w.lower() and w.isalpha() for w in STOPWORDS)
    assert {"the", "how", "what", "should"} <= STOPWORDS
    assert "filter" not in STOPWORDS and "not" in STOPWORDS


@pytest.mark.parametrize("text,n", [
    ("one two three", 3), ("9.5 bar", 2), ("it's fine", 2), ("v2.1.0 ok", 2),
    ("", 0), ("  \n ", 0), ("a-b c", 3), ("# Heading here", 2),
])
def test_count_words(text, n):
    assert count_words(text) == n
    assert len(word_spans(text)) == n


def test_word_spans_point_at_words():
    t = "Fit the blind basket."
    assert [t[a:b] for a, b in word_spans(t)] == ["Fit", "the", "blind", "basket"]


@pytest.mark.parametrize("text,want", [
    ("One. Two. Three.", ["One.", "Two.", "Three."]),
    ("Set 9.5 bar. Then wait!", ["Set 9.5 bar.", "Then wait!"]),
    ("Why? Because.", ["Why?", "Because."]),
    ("# Title\n\nBody text here", ["# Title", "Body text here"]),
    ("no end", ["no end"]),
    ("", []),
    ("  padded.   next  ", ["padded.", "next"]),
    ("Line one\nstill one. Two.", ["Line one\nstill one.", "Two."]),
])
def test_sentences(text, want):
    assert [text[a:b] for a, b in sentence_spans(text)] == want


@pytest.mark.parametrize("text,want", [
    ("Hello   World", "hello world"),
    ("## Heading\n\nBody", "heading body"),
    ("  a\tb\nc ", "a b c"),
    ("#tag stays", "tag stays"),
])
def test_normalize(text, want):
    assert normalize(text) == want


@pytest.mark.parametrize("chunk,span,ok", [
    ("Descale every 60 litres.", "every 60 litres", True),
    ("Descale every 60\nlitres.", "EVERY 60 LITRES", True),
    ("Descale every 60", "every 60 litres", False),
    ("anything", "", False),
    ("Stop.\n\nRepeat five times.", "Stop. Repeat five times.", True),
    ("## Procedure\n\nFit it.", "Procedure Fit it.", True),
])
def test_contains_span(chunk, span, ok):
    assert contains_span(chunk, span) is ok
