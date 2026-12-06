"""Three ways to cut documents into chunks, all as character ranges into the original text.

Keeping chunks as (doc, start, end) ranges means a chunk is always a real slice of a real
document: span coverage is a substring test, a boundary that splits an answer can be pointed
at, and the HTML report ships each document once instead of every overlapping chunk.

- fixed: `size` words per chunk, `overlap` words shared with the next chunk.
- paragraph: one chunk per blank-line block; a heading joins the block under it; a block over
  `max_words` is packed sentence by sentence into several chunks.
- sentence: `window` sentences per chunk, starting every `stride` sentences.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .corpus import Doc, InputError
from .text import count_words, sentence_spans, word_spans

KINDS = ("fixed", "paragraph", "sentence")


@dataclass(frozen=True)
class Chunk:
    id: str
    doc: int
    start: int
    end: int
    text: str


@dataclass(frozen=True)
class ChunkerSpec:
    kind: str
    size: int = 120
    overlap: int = 20
    max_words: int = 160
    window: int = 3
    stride: int = 2
    name: str = ""

    @property
    def label(self) -> str:
        if self.name:
            return self.name
        if self.kind == "fixed":
            return f"fixed-{self.size}/{self.overlap}"
        if self.kind == "paragraph":
            return "paragraph"
        return f"sentence-{self.window}/{self.stride}"

    def params(self) -> dict[str, int]:
        if self.kind == "fixed":
            return {"size": self.size, "overlap": self.overlap}
        if self.kind == "paragraph":
            return {"max_words": self.max_words}
        return {"window": self.window, "stride": self.stride}


def spec_from(obj: dict[str, Any]) -> ChunkerSpec:
    """A ChunkerSpec from a config table, with every value checked."""
    kind = obj.get("kind")
    if kind not in KINDS:
        raise InputError(f"chunker kind must be one of {', '.join(KINDS)}, not {kind!r}")
    allowed = {"kind", "name"} | set(ChunkerSpec(kind).params())
    extra = sorted(set(obj) - allowed)
    if extra:
        raise InputError(f"chunker {kind}: unknown key {extra[0]!r}")
    vals: dict[str, Any] = {"kind": kind}
    for k in allowed - {"kind", "name"}:
        if k in obj:
            v = obj[k]
            if not isinstance(v, int) or isinstance(v, bool):
                raise InputError(f"chunker {kind}: {k} must be an integer")
            vals[k] = v
    name = obj.get("name", "")
    if not isinstance(name, str):
        raise InputError(f"chunker {kind}: name must be a string")
    spec = ChunkerSpec(**vals, name=name)
    validate(spec)
    return spec


def validate(s: ChunkerSpec) -> None:
    if s.kind == "fixed":
        if s.size < 1:
            raise InputError("fixed chunker: size must be at least 1")
        if not 0 <= s.overlap < s.size:
            raise InputError("fixed chunker: overlap must be at least 0 and below size")
    elif s.kind == "paragraph":
        if s.max_words < 1:
            raise InputError("paragraph chunker: max_words must be at least 1")
    elif s.kind == "sentence":
        if s.window < 1 or s.stride < 1:
            raise InputError("sentence chunker: window and stride must be at least 1")
        if s.stride > s.window:
            raise InputError("sentence chunker: stride above window would skip sentences")


def fixed_ranges(text: str, size: int, overlap: int) -> list[tuple[int, int]]:
    words = word_spans(text)
    if not words:
        return []
    step = size - overlap
    out = []
    i = 0
    while True:
        last = min(i + size, len(words)) - 1
        out.append((words[i][0], words[last][1]))
        if i + size >= len(words):
            break
        i += step
    return out


def blocks(text: str) -> list[tuple[int, int]]:
    """Blank-line separated blocks, a heading line glued to the block after it."""
    raw = []
    pos = 0
    for part in text.split("\n\n"):
        a, b = pos, pos + len(part)
        pos = b + 2
        while a < b and text[a].isspace():
            a += 1
        while b > a and text[b - 1].isspace():
            b -= 1
        if b > a:
            raw.append((a, b))
    out: list[tuple[int, int]] = []
    pending: int | None = None
    for a, b in raw:
        block = text[a:b]
        is_heading = block.startswith("#") and "\n" not in block
        if pending is not None:
            a = pending
            pending = None
        if is_heading:
            pending = a
            continue
        out.append((a, b))
    if pending is not None:
        out.append((pending, len(text.rstrip())))
    return out


def paragraph_ranges(text: str, max_words: int) -> list[tuple[int, int]]:
    out = []
    for a, b in blocks(text):
        if count_words(text[a:b]) <= max_words:
            out.append((a, b))
            continue
        cur: tuple[int, int] | None = None
        used = 0
        for sa, sb in sentence_spans(text[a:b]):
            n = count_words(text[a + sa:a + sb])
            if cur is not None and used + n > max_words:
                out.append(cur)
                cur, used = None, 0
            cur = (a + sa, a + sb) if cur is None else (cur[0], a + sb)
            used += n
        if cur is not None:
            out.append(cur)
    return out


def sentence_ranges(text: str, window: int, stride: int) -> list[tuple[int, int]]:
    sents = sentence_spans(text)
    out = []
    i = 0
    while i < len(sents):
        last = min(i + window, len(sents)) - 1
        out.append((sents[i][0], sents[last][1]))
        if i + window >= len(sents):
            break
        i += stride
    return out


def ranges(spec: ChunkerSpec, text: str) -> list[tuple[int, int]]:
    if spec.kind == "fixed":
        return fixed_ranges(text, spec.size, spec.overlap)
    if spec.kind == "paragraph":
        return paragraph_ranges(text, spec.max_words)
    return sentence_ranges(text, spec.window, spec.stride)


def chunk(spec: ChunkerSpec, docs: list[Doc]) -> list[Chunk]:
    out = []
    for di, d in enumerate(docs):
        for n, (a, b) in enumerate(ranges(spec, d.text)):
            out.append(Chunk(f"{d.id}#{n}", di, a, b, d.text[a:b]))
    return out
