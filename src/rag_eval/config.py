"""The evaluation grid, read from a TOML file or built from defaults.

    [eval]
    k = [1, 3, 5, 10]        # cutoffs to report
    primary_k = 5            # the cutoff that ranks configs and defines a miss
    rank_by = "answered"     # recall, precision, mrr, ndcg, hit, span or answered
    bootstrap = 1000         # resamples for the 95% intervals (0 turns them off)
    seed = 7                 # bootstrap seed
    vocab_overlap_max = 0.34 # a miss with at most this share of query terms in the right
                             # document is called a vocabulary mismatch

    [[chunker]]              # one table per chunker: fixed, paragraph or sentence
    kind = "fixed"
    size = 120
    overlap = 20

    [[retriever]]            # one table per retriever: bm25, tfidf, embed or hybrid
    kind = "bm25"
    k1 = 1.2
    b = 0.75

    [embed]                  # used only with --embed-url
    model = "nomic-embed-text"
    batch = 32
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from . import chunking, retrieval
from .chunking import ChunkerSpec
from .corpus import InputError
from .metrics import METRICS
from .retrieval import RetrieverSpec

DEFAULT_CHUNKERS = (
    ChunkerSpec("fixed", size=120, overlap=20),
    ChunkerSpec("paragraph", max_words=160),
    ChunkerSpec("sentence", window=3, stride=2),
)
DEFAULT_RETRIEVERS = (
    RetrieverSpec("bm25"),
    RetrieverSpec("tfidf"),
    RetrieverSpec("hybrid", of=("bm25", "tfidf")),
)


@dataclass(frozen=True)
class Config:
    chunkers: tuple[ChunkerSpec, ...] = DEFAULT_CHUNKERS
    retrievers: tuple[RetrieverSpec, ...] = DEFAULT_RETRIEVERS
    ks: tuple[int, ...] = (1, 3, 5, 10)
    primary_k: int = 5
    rank_by: str = "answered"
    bootstrap: int = 1000
    seed: int = 7
    ci_level: float = 0.95
    vocab_overlap_max: float = 0.34
    embed_model: str = "nomic-embed-text"
    embed_batch: int = 32
    notes: tuple[str, ...] = field(default=())

    @property
    def depth(self) -> int:
        return max(self.ks)

    def settings(self) -> dict[str, Any]:
        return {"k": list(self.ks), "primary_k": self.primary_k, "rank_by": self.rank_by,
                "bootstrap": self.bootstrap, "seed": self.seed, "ci_level": self.ci_level,
                "vocab_overlap_max": self.vocab_overlap_max}


def _int(v: object, name: str, lo: int) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v < lo:
        raise InputError(f"config: {name} must be an integer of at least {lo}")
    return v


def validate(c: Config) -> Config:
    if not c.chunkers:
        raise InputError("config: at least one chunker")
    if not c.retrievers:
        raise InputError("config: at least one retriever")
    if not c.ks or any(k < 1 for k in c.ks):
        raise InputError("config: k must list cutoffs of at least 1")
    ks = tuple(sorted(set(c.ks)))
    if c.primary_k not in ks:
        ks = tuple(sorted({*ks, c.primary_k}))
    if c.rank_by not in METRICS:
        raise InputError(f"config: rank_by must be one of {', '.join(METRICS)}")
    if not 0 < c.ci_level < 1:
        raise InputError("config: ci_level must be between 0 and 1")
    if not 0 <= c.vocab_overlap_max <= 1:
        raise InputError("config: vocab_overlap_max must be between 0 and 1")
    for kind, labels in (("chunker", [s.label for s in c.chunkers]),
                         ("retriever", [s.label for s in c.retrievers])):
        dupes = sorted({x for x in labels if labels.count(x) > 1})
        if dupes:
            raise InputError(f"config: two {kind}s are both named {dupes[0]!r}; "
                             "give one a name")
    return replace(c, ks=ks)


def from_dict(data: dict[str, Any]) -> Config:
    known = {"eval", "chunker", "retriever", "embed"}
    extra = sorted(set(data) - known)
    if extra:
        raise InputError(f"config: unknown table [{extra[0]}]")
    ev = data.get("eval", {})
    if not isinstance(ev, dict):
        raise InputError("config: [eval] must be a table")
    allowed = {"k", "primary_k", "rank_by", "bootstrap", "seed", "ci_level", "vocab_overlap_max"}
    extra = sorted(set(ev) - allowed)
    if extra:
        raise InputError(f"config: unknown key eval.{extra[0]}")
    kw: dict[str, Any] = {}
    if "k" in ev:
        ks = ev["k"]
        if isinstance(ks, int) and not isinstance(ks, bool):
            ks = [ks]
        if not isinstance(ks, list) or not ks:
            raise InputError("config: eval.k must be an integer or a list of integers")
        kw["ks"] = tuple(_int(k, "eval.k", 1) for k in ks)
    if "primary_k" in ev:
        kw["primary_k"] = _int(ev["primary_k"], "eval.primary_k", 1)
    elif "ks" in kw:
        kw["primary_k"] = 5 if 5 in kw["ks"] else max(kw["ks"])
    if "rank_by" in ev:
        kw["rank_by"] = ev["rank_by"]
    if "bootstrap" in ev:
        kw["bootstrap"] = _int(ev["bootstrap"], "eval.bootstrap", 0)
    if "seed" in ev:
        kw["seed"] = _int(ev["seed"], "eval.seed", 0)
    for key in ("ci_level", "vocab_overlap_max"):
        if key in ev:
            v = ev[key]
            if isinstance(v, bool) or not isinstance(v, (int, float)):
                raise InputError(f"config: eval.{key} must be a number")
            kw[key] = float(v)
    for key, maker, field_name in (("chunker", chunking.spec_from, "chunkers"),
                                   ("retriever", retrieval.spec_from, "retrievers")):
        if key in data:
            tables = data[key]
            if not isinstance(tables, list) or not all(isinstance(t, dict) for t in tables):
                raise InputError(f"config: use [[{key}]] tables")
            kw[field_name] = tuple(maker(t) for t in tables)
    emb = data.get("embed", {})
    if not isinstance(emb, dict):
        raise InputError("config: [embed] must be a table")
    extra = sorted(set(emb) - {"model", "batch"})
    if extra:
        raise InputError(f"config: unknown key embed.{extra[0]}")
    if "model" in emb:
        if not isinstance(emb["model"], str) or not emb["model"]:
            raise InputError("config: embed.model must be a string")
        kw["embed_model"] = emb["model"]
    if "batch" in emb:
        kw["embed_batch"] = _int(emb["batch"], "embed.batch", 1)
    return validate(Config(**kw))


def load(path: str | Path | None) -> Config:
    if path is None:
        return validate(Config())
    p = Path(path)
    if not p.is_file():
        raise InputError(f"config file not found: {p}")
    try:
        data = tomllib.loads(p.read_text(encoding="utf-8-sig"))
    except tomllib.TOMLDecodeError as e:
        raise InputError(f"{p.name}: not valid TOML ({e})") from None
    return from_dict(data)


def uses_embedding(r: RetrieverSpec, specs: tuple[RetrieverSpec, ...]) -> bool:
    """An embed retriever, or a hybrid with one among its parts (by kind or by label)."""
    if r.kind == "embed":
        return True
    named = {s.label for s in specs if s.kind == "embed"} | {"embed"}
    return r.kind == "hybrid" and any(p in named for p in r.of)


def with_embedding(c: Config) -> Config:
    """Add the embed retriever and a BM25 + embed hybrid, unless the config names them."""
    kinds = {r.kind for r in c.retrievers}
    extra: list[RetrieverSpec] = []
    if "embed" not in kinds:
        extra.append(RetrieverSpec("embed"))
    if not any(uses_embedding(r, c.retrievers) for r in c.retrievers if r.kind == "hybrid"):
        extra.append(RetrieverSpec("hybrid", of=("bm25", "embed"), name="hybrid-embed"))
    return validate(replace(c, retrievers=c.retrievers + tuple(extra)))


def without_embedding(c: Config) -> Config:
    """Drop embedding retrievers (and hybrids built on them) when no URL was given."""
    keep = tuple(r for r in c.retrievers if not uses_embedding(r, c.retrievers))
    dropped = len(c.retrievers) - len(keep)
    if not dropped:
        return c
    if not keep:
        raise InputError("config: every retriever needs embeddings; pass --embed-url")
    note = f"{dropped} embedding retriever(s) skipped: no --embed-url given"
    return replace(c, retrievers=keep, notes=c.notes + (note,))


def _pick(specs: tuple[Any, ...], names: list[str], kinds: tuple[str, ...], make: Any,
          what: str) -> tuple[Any, ...]:
    out: list[Any] = []
    for n in names:
        hits = [s for s in specs if n in (s.label, s.kind)]
        if not hits and n in kinds:
            hits = [make(n)]
        if not hits:
            raise InputError(f"no {what} named {n!r} in the config")
        out.extend(h for h in hits if h not in out)
    return tuple(out)


def subset(c: Config, chunkers: list[str] | None, retrievers: list[str] | None,
           ks: list[int] | None) -> Config:
    """Narrow the grid from the command line, by kind or by label. A kind the config does
    not list is added with its defaults, so `--chunker sentence` always works."""
    if chunkers:
        c = replace(c, chunkers=_pick(c.chunkers, chunkers, chunking.KINDS, ChunkerSpec,
                                      "chunker"))
    if retrievers:
        c = replace(c, retrievers=_pick(c.retrievers, retrievers, retrieval.KINDS,
                                        RetrieverSpec, "retriever"))
    if ks:
        primary = c.primary_k if c.primary_k in ks else (5 if 5 in ks else max(ks))
        c = replace(c, ks=tuple(ks), primary_k=primary)
    return validate(c)
