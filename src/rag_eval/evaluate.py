"""Run the grid (every chunker x every retriever), score every question at every k, rank the
configs with paired bootstrap intervals, and explain the questions no config answers.

A config answers a question at k when a relevant document has a chunk in the top k and, if
the question gives an answer span, a top-k chunk holds the whole span. Every miss gets one
cause, decided in this order:

- split:       a relevant document was retrieved, but no chunk of it under this chunker holds
               the whole span: the span straddles a chunk boundary, so no ranking can fix it.
- wrong_chunk: a relevant document was retrieved and some chunk holds the span, but that
               chunk ranked below k.
- vocabulary:  no relevant document in the top k, and at most vocab_overlap_max of the
               question's terms occur in any relevant document: the words do not match.
- distractor:  no relevant document in the top k although the words do match: other
               documents outrank it. The top-ranked one is named.

A question every config misses takes the cause most configs agree on (ties go to the order
above), so a group in the failure browser reads as "what to fix": chunking, ranking depth,
query rewriting or document cleanup.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Sequence
from typing import Any

from . import __version__
from .chunking import Chunk, chunk
from .config import Config, validate
from .corpus import Corpus, relevant_docs
from .metrics import (
    METRICS,
    at_k,
    bootstrap_ci,
    bootstrap_ci_ragged,
    mean,
    paired_diff_ci,
    resamples,
    subsample,
)
from .retrieval import Embedder, Index, Retriever, build
from .text import contains_span, count_words, normalize, terms

CAUSES = ("split", "wrong_chunk", "vocabulary", "distractor")
CAUSE_TEXT = {
    "split": "Answer split across a chunk boundary",
    "wrong_chunk": "Right document, answer chunk ranked too low",
    "vocabulary": "Vocabulary mismatch",
    "distractor": "A distractor document outranks the right one",
}


def r6(x: float) -> float:
    return round(x, 6)


def overlap(question: str, relevant_terms: set[str]) -> float:
    """Share of the question's distinct terms that occur in its relevant documents."""
    q = set(terms(question))
    return len(q & relevant_terms) / len(q) if q else 0.0


def classify(ranked: Sequence[int], chunks: Sequence[Chunk], doc_ids: Sequence[str],
             relevant: set[str], k: int, span_ok_chunks: set[int] | None,
             span_in_doc: bool, vocab: float, vocab_max: float) -> tuple[str, str | None]:
    """The cause of one miss, plus the outranking document for a distractor."""
    top = list(ranked[:k])
    hit = any(doc_ids[chunks[i].doc] in relevant for i in top)
    if hit:
        if span_ok_chunks is not None and not span_ok_chunks and span_in_doc:
            return "split", None
        return "wrong_chunk", None
    if vocab <= vocab_max or not top:
        return "vocabulary", None
    return "distractor", doc_ids[chunks[top[0]].doc]


def verdict(causes: dict[str, str]) -> str:
    counts = Counter(causes.values())
    best = max(counts.values())
    return next(c for c in CAUSES if counts.get(c) == best)


def evaluate(corpus: Corpus, cfg: Config, embed: Embedder | None = None,
             named_inputs: tuple[str, str] = ("docs", "questions.jsonl")) -> dict[str, Any]:
    cfg = validate(cfg)
    docs, questions = corpus.docs, corpus.questions
    doc_ids = [d.id for d in docs]
    relevant = [relevant_docs(q, docs) for q in questions]
    doc_terms = [set(terms(d.text)) for d in docs]
    index_of = corpus.index
    vocab = []
    for rel, q in zip(relevant, questions, strict=True):
        pool: set[str] = set()
        for d in rel:
            pool |= doc_terms[index_of[d]]
        vocab.append(r6(overlap(q.question, pool)))
    span_in_doc = [q.answer is not None and any(contains_span(docs[index_of[d]].text, q.answer)
                                                for d in rel)
                   for q, rel in zip(questions, relevant, strict=True)]
    depth = cfg.depth
    named = {r.label: r for r in cfg.retrievers}
    texts = [q.question for q in questions]

    chunk_info = []
    configs: list[dict[str, Any]] = []
    per_q: list[dict[str, Any]] = [{} for _ in questions]
    values: dict[str, dict[int, dict[str, list[float | None]]]] = {}
    for cs in cfg.chunkers:
        chunks = chunk(cs, docs)
        norm = [normalize(c.text) for c in chunks]
        by_doc: dict[int, list[int]] = {}
        for i, c in enumerate(chunks):
            by_doc.setdefault(c.doc, []).append(i)
        span_chunks: list[set[int] | None] = []
        for q, rel in zip(questions, relevant, strict=True):
            if q.answer is None:
                span_chunks.append(None)
                continue
            needle = normalize(q.answer)
            span_chunks.append({i for d in rel for i in by_doc.get(index_of[d], ())
                                if needle in norm[i]})
        words = [count_words(c.text) for c in chunks]
        chunk_info.append({
            "label": cs.label, "kind": cs.kind, "params": cs.params(), "chunks": len(chunks),
            "mean_words": r6(mean(words)), "max_words": max(words, default=0),
            "ranges": [[c.doc, c.start, c.end] for c in chunks],
            "split_spans": sum(1 for s, ok in zip(span_chunks, span_in_doc, strict=True)
                               if s is not None and not s and ok),
        })
        index = Index.build(chunks)
        built: dict[str, Retriever] = {}
        for rs in cfg.retrievers:
            retriever = built.get(rs.label) or build(rs, chunks, index=index, embed=embed,
                                                     named=named, built=built)
            built[rs.label] = retriever
            rankings = retriever.search_all(texts, depth)
            cid = f"{cs.label} + {rs.label}"
            vals: dict[int, dict[str, list[float | None]]] = {
                k: {m: [] for m in METRICS} for k in cfg.ks}
            for qi, (q, ranking) in enumerate(zip(questions, rankings, strict=True)):
                ranked = [i for i, _ in ranking]
                rdocs = [doc_ids[chunks[i].doc] for i in ranked]
                needle = normalize(q.answer) if q.answer is not None else ""
                covers = [bool(needle) and needle in norm[i] for i in ranked]
                rec: dict[str, Any] = {
                    "ranked": [[i, round(s, 4)] for i, s in ranking],
                    "m": {},
                }
                for k in cfg.ks:
                    m = at_k(rdocs, covers, relevant[qi], k, q.answer is not None)
                    rec["m"][str(k)] = {n: (None if v is None else r6(v)) for n, v in m.items()}
                    for n in METRICS:
                        vals[k][n].append(m[n])
                if not rec["m"][str(cfg.primary_k)]["answered"]:
                    cause, distractor = classify(
                        ranked, chunks, doc_ids, set(relevant[qi]), cfg.primary_k,
                        span_chunks[qi], span_in_doc[qi], vocab[qi], cfg.vocab_overlap_max)
                    rec["cause"] = cause
                    if distractor:
                        rec["distractor"] = distractor
                per_q[qi][cid] = rec
            values[cid] = vals
            configs.append({"id": cid, "chunker": cs.label, "retriever": rs.label})

    idx = resamples(len(questions), cfg.bootstrap, cfg.seed)
    span_pos = [i for i, q in enumerate(questions) if q.answer is not None]
    span_idx = subsample(idx, span_pos) if idx else []
    for c in configs:
        c["metrics"] = {}
        for k in cfg.ks:
            out = {}
            for n in METRICS:
                raw = values[c["id"]][k][n]
                if n == "span":
                    vs = [float(v) for v in raw if v is not None]
                    lo, hi = bootstrap_ci_ragged(vs, span_idx, cfg.ci_level)
                else:
                    vs = [float(v) for v in raw if v is not None]
                    lo, hi = bootstrap_ci(vs, idx, cfg.ci_level)
                out[n] = {"mean": r6(mean(vs)), "lo": r6(lo), "hi": r6(hi), "n": len(vs)}
            c["metrics"][str(k)] = out

    ranking = rank_configs(configs, values, cfg, span_idx if cfg.rank_by == "span" else idx)
    qrows = []
    for qi, q in enumerate(questions):
        answered = sum(1 for c in configs
                       if per_q[qi][c["id"]]["m"][str(cfg.primary_k)]["answered"])
        qrows.append({
            "id": q.id, "question": q.question, "expected_docs": list(q.expected_docs),
            "relevant": list(relevant[qi]), "answer": q.answer, "tags": list(q.tags),
            "overlap": vocab[qi], "answered_by": answered, "results": per_q[qi],
        })
    failures = explain(qrows, configs)
    return {
        "tool": {"name": "rag-eval", "version": __version__},
        "settings": cfg.settings(),
        "input": {
            "docs_name": named_inputs[0], "questions_name": named_inputs[1],
            "docs": len(docs), "questions": len(questions),
            "words": sum(count_words(d.text) for d in docs),
            "with_span": len(span_pos),
            "with_docs": sum(1 for q in questions if q.expected_docs),
            "tags": sorted({t for q in questions for t in q.tags}),
        },
        "chunkers": chunk_info,
        "retrievers": [{"label": r.label, "kind": r.kind, "params": r.params()}
                       for r in cfg.retrievers],
        "configs": configs,
        "ranking": ranking,
        "questions": qrows,
        "failures": failures,
        "warnings": list(corpus.warnings) + list(cfg.notes),
        "docs": [{"id": d.id, "title": d.title} for d in docs],
    }


def rank_configs(configs: list[dict[str, Any]],
                 values: dict[str, dict[int, dict[str, list[float | None]]]], cfg: Config,
                 idx: list[list[int]]) -> list[dict[str, Any]]:
    """Order configs by rank_by at primary_k, each with its paired difference from the best.
    `tied` means the interval of that difference includes zero. Span coverage is defined on
    questions with a span only, so for it the vectors and resamples cover just those."""
    k, metric = cfg.primary_k, cfg.rank_by

    def vec(cid: str) -> list[float]:
        return [float(v) for v in values[cid][k][metric] if v is not None]

    order = sorted(configs, key=lambda c: (-c["metrics"][str(k)][metric]["mean"], c["id"]))
    best = vec(order[0]["id"])
    out = []
    for rank, c in enumerate(order, 1):
        m = c["metrics"][str(k)][metric]
        d, lo, hi = paired_diff_ci(vec(c["id"]), best, idx, cfg.ci_level) if idx else (
            mean(vec(c["id"])) - mean(best), 0.0, 0.0)
        out.append({"rank": rank, "config": c["id"], "chunker": c["chunker"],
                    "retriever": c["retriever"], "value": m["mean"], "lo": m["lo"],
                    "hi": m["hi"], "delta": r6(d), "delta_lo": r6(lo), "delta_hi": r6(hi),
                    "tied": rank == 1 or (lo <= 0 <= hi and bool(idx))})
    return out


def explain(qrows: list[dict[str, Any]], configs: list[dict[str, Any]]) -> dict[str, Any]:
    misses = []
    for q in qrows:
        if q["answered_by"]:
            continue
        causes = {c["id"]: q["results"][c["id"]]["cause"] for c in configs}
        cause = verdict(causes)
        distractors = Counter(q["results"][c["id"]].get("distractor") for c in configs
                              if q["results"][c["id"]].get("distractor"))
        row = {"id": q["id"], "cause": cause, "causes": dict(Counter(causes.values()))}
        if cause == "distractor" and distractors:
            row["distractor"] = sorted(distractors.items(), key=lambda x: (-x[1], x[0]))[0][0]
        misses.append(row)
    groups = {c: [m["id"] for m in misses if m["cause"] == c] for c in CAUSES}
    return {"every_config_misses": misses, "groups": groups,
            "labels": {c: CAUSE_TEXT[c] for c in CAUSES}}



