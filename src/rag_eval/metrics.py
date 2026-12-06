"""Per-question retrieval metrics at a cutoff k, and seeded bootstrap intervals.

Relevance is judged per document: a chunk is relevant when its document is one of the
question's relevant documents. Recall, nDCG and hit rate count each relevant document once,
at the rank of its first chunk; precision counts chunks, since every chunk spends context.

- recall@k     share of relevant documents with a chunk in the top k
- precision@k  share of the k slots holding a relevant chunk (empty slots count as misses)
- mrr@k        1 / rank of the first relevant chunk, 0 if none in the top k
- ndcg@k       DCG of first-hit-per-document gains over the ideal DCG for min(k, |relevant|)
- hit@k        1 if any relevant chunk is in the top k
- span@k       1 if a top-k chunk contains the whole answer span (questions with a span only)
- answered@k   hit, and span covered when the question has a span: the question is solved
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence

METRICS = ("recall", "precision", "mrr", "ndcg", "hit", "span", "answered")


def ideal_dcg(n_relevant: int, k: int) -> float:
    return sum(1 / math.log2(i + 2) for i in range(min(k, n_relevant)))


def at_k(ranked_docs: Sequence[str], covers: Sequence[bool], relevant: Sequence[str], k: int,
         has_span: bool) -> dict[str, float | None]:
    """Metrics for one ranking. ranked_docs[i] is the doc of the chunk at rank i + 1 and
    covers[i] says whether that chunk holds the answer span."""
    rel = set(relevant)
    topk = list(ranked_docs[:k])
    seen: set[str] = set()
    dcg = 0.0
    first = 0
    rel_chunks = 0
    for i, d in enumerate(topk):
        if d in rel:
            rel_chunks += 1
            if not first:
                first = i + 1
            if d not in seen:
                seen.add(d)
                dcg += 1 / math.log2(i + 2)
    idcg = ideal_dcg(len(rel), k)
    hit = 1.0 if seen else 0.0
    span = (1.0 if any(covers[:k]) else 0.0) if has_span else None
    return {
        "recall": len(seen) / len(rel) if rel else 0.0,
        "precision": rel_chunks / k,
        "mrr": 1 / first if first else 0.0,
        "ndcg": dcg / idcg if idcg else 0.0,
        "hit": hit,
        "span": span,
        "answered": hit * (span if span is not None else 1.0),
    }


def mean(values: Sequence[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def resamples(n: int, b: int, seed: int) -> list[list[int]]:
    """Index lists for b bootstrap resamples of n items. Shared by every config, so the
    intervals are paired: two configs are compared on the same resampled question sets."""
    rng = random.Random(seed)
    return [[rng.randrange(n) for _ in range(n)] for _ in range(b)] if n else []


def percentile(sorted_vals: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks (numpy's default)."""
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo = math.floor(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def bootstrap_ci(values: Sequence[float], idx: Sequence[Sequence[int]],
                 level: float = 0.95) -> tuple[float, float]:
    """Percentile interval of the mean over the given resamples."""
    if not values or not idx:
        m = mean(values)
        return (m, m)
    get = values.__getitem__
    n = len(values)
    means = sorted(sum(map(get, r)) / n for r in idx)
    tail = (1 - level) / 2
    return (percentile(means, tail), percentile(means, 1 - tail))


def paired_diff_ci(a: Sequence[float], b: Sequence[float], idx: Sequence[Sequence[int]],
                   level: float = 0.95) -> tuple[float, float, float]:
    """Mean of a - b with a paired bootstrap interval. The resamples may be ragged (see
    subsample), so a metric defined on a subset of questions pairs on that subset."""
    d = [x - y for x, y in zip(a, b, strict=True)]
    lo, hi = bootstrap_ci_ragged(d, idx, level)
    return (mean(d), lo, hi)


def subsample(idx: Sequence[Sequence[int]], keep: Sequence[int]) -> list[list[int]]:
    """Resamples restricted to the positions in keep (for metrics defined on a subset, such
    as span coverage on questions that have a span), re-indexed into that subset."""
    where = {q: i for i, q in enumerate(keep)}
    out = []
    for r in idx:
        sub = [where[q] for q in r if q in where]
        out.append(sub)
    return out


def bootstrap_ci_ragged(values: Sequence[float], idx: Sequence[Sequence[int]],
                        level: float = 0.95) -> tuple[float, float]:
    """Like bootstrap_ci, but each resample may have its own length."""
    if not values or not idx:
        m = mean(values)
        return (m, m)
    get = values.__getitem__
    means = sorted(sum(map(get, r)) / len(r) for r in idx if r)
    if not means:
        m = mean(values)
        return (m, m)
    tail = (1 - level) / 2
    return (percentile(means, tail), percentile(means, 1 - tail))
