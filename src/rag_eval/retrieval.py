"""Retrievers: Okapi BM25, TF-IDF cosine, an optional embedding retriever, and RRF fusion.

Every retriever answers `search_all(queries, depth)` with, per query, a list of
(chunk index, score) sorted by score, ties broken by chunk index so runs are reproducible.
Chunks that share no term with the query are not returned at all: a ranking padded with
zero-score chunks would put arbitrary text in the top k and flatter nothing but noise.
"""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Protocol

from .chunking import Chunk
from .corpus import InputError
from .text import terms

Ranking = list[tuple[int, float]]
KINDS = ("bm25", "tfidf", "embed", "hybrid")


class Retriever(Protocol):
    def search_all(self, queries: Sequence[str], depth: int) -> list[Ranking]: ...


@dataclass(frozen=True)
class RetrieverSpec:
    kind: str
    k1: float = 1.2
    b: float = 0.75
    rrf_k: int = 60
    of: tuple[str, ...] = ("bm25", "tfidf")
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or self.kind

    def params(self) -> dict[str, Any]:
        if self.kind == "bm25":
            return {"k1": self.k1, "b": self.b}
        if self.kind == "hybrid":
            return {"of": list(self.of), "rrf_k": self.rrf_k}
        return {}


def spec_from(obj: dict[str, Any]) -> RetrieverSpec:
    kind = obj.get("kind")
    if kind not in KINDS:
        raise InputError(f"retriever kind must be one of {', '.join(KINDS)}, not {kind!r}")
    allowed = {"kind", "name"} | set(RetrieverSpec(kind).params())
    extra = sorted(set(obj) - allowed)
    if extra:
        raise InputError(f"retriever {kind}: unknown key {extra[0]!r}")
    vals: dict[str, Any] = {"kind": kind}
    for k in ("k1", "b"):
        if k in obj:
            v = obj[k]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InputError(f"retriever {kind}: {k} must be a number")
            vals[k] = float(v)
    if "rrf_k" in obj:
        v = obj["rrf_k"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise InputError(f"retriever {kind}: rrf_k must be a positive integer")
        vals["rrf_k"] = v
    if "of" in obj:
        v = obj["of"]
        if not isinstance(v, list) or len(v) < 2 or not all(isinstance(x, str) for x in v):
            raise InputError(f"retriever {kind}: of must list at least two retriever names")
        vals["of"] = tuple(v)
    name = obj.get("name", "")
    if not isinstance(name, str):
        raise InputError(f"retriever {kind}: name must be a string")
    spec = RetrieverSpec(**vals, name=name)
    if spec.k1 < 0 or not 0 <= spec.b <= 1:
        raise InputError("bm25: k1 must be at least 0 and b between 0 and 1")
    return spec


def top(scores: dict[int, float], depth: int) -> Ranking:
    ranked = sorted(((i, s) for i, s in scores.items() if s > 0), key=lambda x: (-x[1], x[0]))
    return ranked[:depth]


@dataclass
class Index:
    """Postings over chunk terms, shared by BM25 and TF-IDF."""

    n: int
    lengths: list[int]
    postings: dict[str, list[tuple[int, int]]]

    @classmethod
    def build(cls, chunks: Sequence[Chunk]) -> Index:
        postings: dict[str, list[tuple[int, int]]] = {}
        lengths = []
        for i, c in enumerate(chunks):
            tf = Counter(terms(c.text))
            lengths.append(sum(tf.values()))
            for t in sorted(tf):
                postings.setdefault(t, []).append((i, tf[t]))
        return cls(len(chunks), lengths, postings)

    def df(self, term: str) -> int:
        return len(self.postings.get(term, ()))


@dataclass
class BM25:
    """Okapi BM25 with the Lucene idf, ln(1 + (N - df + 0.5) / (df + 0.5)), never negative.
    Each distinct query term counts once: a repeated word in the question adds no weight."""

    index: Index
    k1: float = 1.2
    b: float = 0.75
    avgdl: float = field(init=False)

    def __post_init__(self) -> None:
        self.avgdl = (sum(self.index.lengths) / self.index.n) if self.index.n else 0.0

    def idf(self, term: str) -> float:
        df = self.index.df(term)
        return math.log(1 + (self.index.n - df + 0.5) / (df + 0.5))

    def scores(self, query: str) -> dict[int, float]:
        out: dict[int, float] = {}
        avg = self.avgdl or 1.0
        for t in sorted(set(terms(query))):
            idf = self.idf(t)
            for i, tf in self.index.postings.get(t, ()):
                norm = tf + self.k1 * (1 - self.b + self.b * self.index.lengths[i] / avg)
                out[i] = out.get(i, 0.0) + idf * tf * (self.k1 + 1) / norm
        return out

    def search_all(self, queries: Sequence[str], depth: int) -> list[Ranking]:
        return [top(self.scores(q), depth) for q in queries]


@dataclass
class TfIdf:
    """Cosine between (1 + ln tf) * idf vectors, idf = ln((N + 1) / (df + 1)) + 1."""

    index: Index
    norms: list[float] = field(init=False)

    def __post_init__(self) -> None:
        sq = [0.0] * self.index.n
        for t, plist in self.index.postings.items():
            idf = self.idf(t)
            for i, tf in plist:
                sq[i] += ((1 + math.log(tf)) * idf) ** 2
        self.norms = [math.sqrt(v) for v in sq]

    def idf(self, term: str) -> float:
        return math.log((self.index.n + 1) / (self.index.df(term) + 1)) + 1

    def scores(self, query: str) -> dict[int, float]:
        qtf = Counter(terms(query))
        qvec = {t: (1 + math.log(c)) * self.idf(t) for t, c in sorted(qtf.items())}
        qnorm = math.sqrt(sum(v * v for v in qvec.values()))
        out: dict[int, float] = {}
        if not qnorm:
            return out
        for t, qw in qvec.items():
            idf = self.idf(t)
            for i, tf in self.index.postings.get(t, ()):
                out[i] = out.get(i, 0.0) + qw * (1 + math.log(tf)) * idf
        return {i: s / (qnorm * self.norms[i]) for i, s in out.items() if self.norms[i]}

    def search_all(self, queries: Sequence[str], depth: int) -> list[Ranking]:
        return [top(self.scores(q), depth) for q in queries]


Embedder = Callable[[list[str]], list[list[float]]]


def unit(v: Sequence[float]) -> list[float]:
    n = math.sqrt(sum(x * x for x in v))
    return [x / n for x in v] if n else [0.0 for _ in v]


@dataclass
class Dense:
    """Cosine over embeddings from an embedder (see embed.py). Never built unless asked.
    Like the lexical retrievers it returns only positive scores, so a chunk with cosine <= 0
    is left out of the ranking."""

    vectors: list[list[float]]
    embed: Embedder

    @classmethod
    def build(cls, chunks: Sequence[Chunk], embed: Embedder) -> Dense:
        vecs = embed([c.text for c in chunks])
        if len(vecs) != len(chunks):
            raise InputError(f"embedding endpoint returned {len(vecs)} vectors "
                             f"for {len(chunks)} chunks")
        return cls([unit(v) for v in vecs], embed)

    def search_all(self, queries: Sequence[str], depth: int) -> list[Ranking]:
        qv = [unit(v) for v in self.embed(list(queries))]
        out = []
        for q in qv:
            if self.vectors and len(q) != len(self.vectors[0]):
                raise InputError("query and chunk embeddings differ in length")
            scores = {i: sum(a * b for a, b in zip(q, v, strict=True))
                      for i, v in enumerate(self.vectors)}
            out.append(top(scores, depth))
        return out


def rrf(rankings: Sequence[Ranking], k: int, depth: int) -> Ranking:
    """Reciprocal rank fusion: score(c) = sum over rankings of 1 / (k + rank of c)."""
    fused: dict[int, float] = {}
    for ranking in rankings:
        for rank, (i, _) in enumerate(ranking, 1):
            fused[i] = fused.get(i, 0.0) + 1.0 / (k + rank)
    return top(fused, depth)


@dataclass
class Hybrid:
    parts: list[Retriever]
    k: int = 60

    def search_all(self, queries: Sequence[str], depth: int) -> list[Ranking]:
        inner = max(depth * 5, 50)
        each = [p.search_all(queries, inner) for p in self.parts]
        return [rrf([e[qi] for e in each], self.k, depth) for qi in range(len(queries))]


def build(spec: RetrieverSpec, chunks: Sequence[Chunk], *, index: Index | None = None,
          embed: Embedder | None = None,
          named: dict[str, RetrieverSpec] | None = None,
          built: dict[str, Retriever] | None = None) -> Retriever:
    """Build one retriever over chunks. Hybrid parts are looked up by label in `named`,
    and reused from `built` when already made (so chunks are embedded once)."""
    if spec.kind in ("bm25", "tfidf", "hybrid") and index is None:
        index = Index.build(chunks)
    if spec.kind == "bm25":
        assert index is not None
        return BM25(index, spec.k1, spec.b)
    if spec.kind == "tfidf":
        assert index is not None
        return TfIdf(index)
    if spec.kind == "embed":
        if embed is None:
            raise InputError("the embed retriever needs --embed-url")
        return Dense.build(chunks, embed)
    named = named or {}
    parts = []
    for name in spec.of:
        part = named.get(name) or (RetrieverSpec(name) if name in ("bm25", "tfidf", "embed")
                                   else None)
        if part is None or part.kind == "hybrid":
            raise InputError(f"hybrid {spec.label}: unknown part {name!r}")
        if built is not None and name in built:
            parts.append(built[name])
            continue
        made = build(part, chunks, index=index, embed=embed, named=named)
        if built is not None:
            built[name] = made
        parts.append(made)
    return Hybrid(parts, spec.rrf_k)
