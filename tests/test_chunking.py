"""Chunkers: every chunk is a real slice, budgets hold, nothing is lost."""

import random

import pytest

from rag_eval.chunking import (
    ChunkerSpec,
    blocks,
    chunk,
    fixed_ranges,
    paragraph_ranges,
    ranges,
    sentence_ranges,
    spec_from,
)
from rag_eval.corpus import Doc, InputError
from rag_eval.text import count_words, sentence_spans, word_spans

WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu".split()


def lorem(seed, n_paras=4):
    rng = random.Random(seed)
    paras = []
    for p in range(n_paras):
        sents = []
        for _ in range(rng.randint(1, 5)):
            sents.append(" ".join(rng.choice(WORDS) for _ in range(rng.randint(3, 14))) + ".")
        head = f"## Part {p}\n\n" if rng.random() < 0.5 else ""
        paras.append(head + " ".join(sents))
    return "# Title\n\n" + "\n\n".join(paras) + "\n"


TEXTS = [lorem(s) for s in range(12)] + ["one", "", "Just one sentence here.",
                                         "# Only a heading\n"]


@pytest.mark.parametrize("text", TEXTS, ids=range(len(TEXTS)))
@pytest.mark.parametrize("size,overlap", [(1, 0), (5, 2), (8, 0), (20, 5), (50, 49), (200, 20)])
def test_fixed_covers_every_word_with_the_right_overlap(text, size, overlap):
    rs = fixed_ranges(text, size, overlap)
    words = word_spans(text)
    if not words:
        assert rs == []
        return
    starts = {a for a, _ in words}
    for a, b in rs:
        assert a in starts and count_words(text[a:b]) <= size
    assert rs[0][0] == words[0][0] and rs[-1][1] == words[-1][1]
    for (_a1, b1), (a2, _) in zip(rs, rs[1:], strict=False):
        shared = sum(1 for wa, wb in words if wa >= a2 and wb <= b1)
        assert shared == overlap


@pytest.mark.parametrize("text", TEXTS, ids=range(len(TEXTS)))
@pytest.mark.parametrize("max_words", [3, 10, 40, 1000])
def test_paragraph_chunks_stay_inside_blocks(text, max_words):
    rs = paragraph_ranges(text, max_words)
    bl = blocks(text)
    for a, b in rs:
        assert any(ba <= a and b <= bb for ba, bb in bl)
        assert text[a:b] == text[a:b].strip()
    covered = sum(count_words(text[a:b]) for a, b in rs)
    assert covered == count_words(text)


@pytest.mark.parametrize("text", TEXTS, ids=range(len(TEXTS)))
@pytest.mark.parametrize("window,stride", [(1, 1), (2, 1), (3, 2), (3, 3), (5, 2)])
def test_sentence_windows(text, window, stride):
    rs = sentence_ranges(text, window, stride)
    sents = sentence_spans(text)
    assert len(rs) == (0 if not sents else max(1, -(-(len(sents) - window) // stride) + 1))
    for a, b in rs:
        inside = [s for s in sents if s[0] >= a and s[1] <= b]
        assert 1 <= len(inside) <= window
    if sents:
        assert rs[-1][1] == sents[-1][1]


def test_heading_glues_to_the_next_block():
    text = "# T\n\n## Sub\n\nBody one.\n\nBody two."
    got = [text[a:b] for a, b in blocks(text)]
    assert got == ["# T\n\n## Sub\n\nBody one.", "Body two."]


def test_trailing_heading_is_its_own_block():
    text = "Body.\n\n## Tail"
    assert [text[a:b] for a, b in blocks(text)] == ["Body.", "## Tail"]


def test_long_paragraph_packs_sentences():
    text = "One two three. Four five six. Seven eight nine. Ten."
    got = [text[a:b] for a, b in paragraph_ranges(text, 6)]
    assert got == ["One two three. Four five six.", "Seven eight nine. Ten."]


def test_oversized_sentence_stays_whole():
    text = "a b c d e f g h. i j."
    got = [text[a:b] for a, b in paragraph_ranges(text, 3)]
    assert got == ["a b c d e f g h.", "i j."]


def test_chunk_ids_and_text_are_slices():
    docs = [Doc("x", "x", lorem(1)), Doc("y", "y", lorem(2))]
    for spec in (ChunkerSpec("fixed", size=7, overlap=2), ChunkerSpec("paragraph"),
                 ChunkerSpec("sentence")):
        cs = chunk(spec, docs)
        assert cs[0].id == "x#0"
        for c in cs:
            assert c.text == docs[c.doc].text[c.start:c.end]
        assert ranges(spec, docs[0].text) == [(c.start, c.end) for c in cs if c.doc == 0]


@pytest.mark.parametrize("spec,label", [
    (ChunkerSpec("fixed", size=80, overlap=20), "fixed-80/20"),
    (ChunkerSpec("paragraph"), "paragraph"),
    (ChunkerSpec("sentence", window=4, stride=1), "sentence-4/1"),
    (ChunkerSpec("fixed", name="mine"), "mine"),
])
def test_labels(spec, label):
    assert spec.label == label


@pytest.mark.parametrize("obj,msg", [
    ({"kind": "tokens"}, "kind must be"),
    ({}, "kind must be"),
    ({"kind": "fixed", "size": 0}, "size must be"),
    ({"kind": "fixed", "size": 10, "overlap": 10}, "overlap"),
    ({"kind": "fixed", "overlap": -1}, "overlap"),
    ({"kind": "fixed", "size": "10"}, "integer"),
    ({"kind": "fixed", "size": True}, "integer"),
    ({"kind": "fixed", "window": 3}, "unknown key"),
    ({"kind": "paragraph", "max_words": 0}, "max_words"),
    ({"kind": "sentence", "window": 0}, "at least 1"),
    ({"kind": "sentence", "window": 2, "stride": 3}, "skip sentences"),
    ({"kind": "sentence", "name": 3}, "name must be"),
])
def test_spec_errors(obj, msg):
    with pytest.raises(InputError, match=msg):
        spec_from(obj)


def test_spec_from_valid():
    s = spec_from({"kind": "fixed", "size": 64, "overlap": 16, "name": "f64"})
    assert (s.size, s.overlap, s.label, s.params()) == (64, 16, "f64",
                                                        {"size": 64, "overlap": 16})
    assert spec_from({"kind": "sentence"}).params() == {"window": 3, "stride": 2}
    assert spec_from({"kind": "paragraph"}).params() == {"max_words": 160}
