"""Tokens, terms and sentences: the one place text is cut up.

Two views of a document are kept apart on purpose. `word_spans` counts every word, the way a
chunk budget is spent. `terms` is what retrieval matches on: lowercased, stopwords dropped and
a light plural strip, so "filters" finds "filter" but "descale" never finds "limescale".
The HTML report reimplements `terms` in JavaScript for highlighting; a test keeps them equal.
"""

from __future__ import annotations

import re

WORD = re.compile(r"[A-Za-z0-9]+(?:['.][A-Za-z0-9]+)*")
TERM = re.compile(r"[a-z0-9]+")
# A sentence ends at . ! or ? followed by whitespace, or at a blank line. Decimal numbers
# such as 9.5 and version strings such as 2.1.0 stay whole because no space follows the dot.
SENT_END = re.compile(r"(?<=[.!?])\s+|\n\s*\n")

STOPWORDS = frozenset("""
a about above after again against all am an and any are as at be because been before being
below between both but by can could did do does doing down during each few for from further
had has have having he her here hers herself him himself his how i if in into is it its itself
just me more most my myself no nor not now of off on once only or other our ours ourselves out
over own same she should so some such than that the their theirs them themselves then there
these they this those through to too under until up very was we were what when where which
while who whom why will with would you your yours yourself yourselves
""".split())


def stem(word: str) -> str:
    """Strip a plural s: filters -> filter, boxes stays boxe-free (only a bare s goes)."""
    if len(word) > 3 and word.endswith("s") and not word.endswith(("ss", "us", "is")):
        return word[:-1]
    return word


def terms(text: str) -> list[str]:
    """Retrieval terms in order, repeats kept."""
    return [stem(w) for w in TERM.findall(text.lower()) if w not in STOPWORDS]


def word_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of every word, the unit of chunk budgets."""
    return [m.span() for m in WORD.finditer(text)]


def count_words(text: str) -> int:
    return len(WORD.findall(text))


def sentence_spans(text: str) -> list[tuple[int, int]]:
    """Character spans of sentences, trimmed, never empty."""
    out = []
    start = 0
    for m in SENT_END.finditer(text):
        out.append((start, m.start()))
        start = m.end()
    out.append((start, len(text)))
    spans = []
    for a, b in out:
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            spans.append((a, b))
    return spans


def normalize(text: str) -> str:
    """Case and whitespace folded, markdown heading marks dropped: the span-match form."""
    text = re.sub(r"(?m)^\s*#+\s*", "", text)
    return " ".join(text.lower().split())


def contains_span(chunk_text: str, span: str) -> bool:
    needle = normalize(span)
    return bool(needle) and needle in normalize(chunk_text)
