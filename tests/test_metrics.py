"""Metrics against hand-computed values, and the bootstrap."""

import math
import random

import pytest

from rag_eval.metrics import (
    at_k,
    bootstrap_ci,
    bootstrap_ci_ragged,
    ideal_dcg,
    mean,
    paired_diff_ci,
    percentile,
    resamples,
    subsample,
)

L2 = math.log2


@pytest.mark.parametrize("docs,rel,k,want", [
    (["a", "b", "c"], ["a"], 3, {"recall": 1, "precision": 1 / 3, "mrr": 1, "ndcg": 1, "hit": 1}),
    (["x", "a", "c"], ["a"], 3, {"recall": 1, "precision": 1 / 3, "mrr": 0.5,
                                 "ndcg": 1 / L2(3), "hit": 1}),
    (["x", "y", "a"], ["a"], 2, {"recall": 0, "precision": 0, "mrr": 0, "ndcg": 0, "hit": 0}),
    (["a", "a", "b"], ["a", "b"], 3, {"recall": 1, "precision": 1, "mrr": 1,
                                      "ndcg": (1 + 1 / L2(4)) / (1 + 1 / L2(3)), "hit": 1}),
    (["a", "x"], ["a", "b"], 2, {"recall": 0.5, "precision": 0.5, "mrr": 1,
                                 "ndcg": 1 / (1 + 1 / L2(3)), "hit": 1}),
    ([], ["a"], 5, {"recall": 0, "precision": 0, "mrr": 0, "ndcg": 0, "hit": 0}),
    (["a"], ["a"], 5, {"recall": 1, "precision": 0.2, "mrr": 1, "ndcg": 1, "hit": 1}),
    (["b", "x", "x", "a"], ["a", "b", "c"], 4, {
        "recall": 2 / 3, "precision": 0.5, "mrr": 1,
        "ndcg": (1 + 1 / L2(5)) / (1 + 1 / L2(3) + 1 / L2(4)), "hit": 1}),
    (["x", "x", "x", "x", "a"], ["a"], 5, {"recall": 1, "precision": 0.2, "mrr": 0.2,
                                           "ndcg": 1 / L2(6), "hit": 1}),
    (["a", "b"], [], 2, {"recall": 0, "precision": 0, "mrr": 0, "ndcg": 0, "hit": 0}),
])
def test_at_k(docs, rel, k, want):
    got = at_k(docs, [False] * len(docs), rel, k, False)
    for name, v in want.items():
        assert got[name] == pytest.approx(v), name
    assert got["span"] is None and got["answered"] == got["hit"]


@pytest.mark.parametrize("covers,k,span,answered", [
    ([False, True], 2, 1.0, 1.0),
    ([False, True], 1, 0.0, 0.0),
    ([False, False], 2, 0.0, 0.0),
    ([True, False], 1, 1.0, 1.0),
])
def test_span_and_answered(covers, k, span, answered):
    got = at_k(["a", "a"], covers, ["a"], k, True)
    assert got["span"] == span and got["answered"] == answered


def test_span_without_hit_is_not_answered():
    got = at_k(["x"], [True], ["a"], 1, True)
    assert got["span"] == 1.0 and got["hit"] == 0.0 and got["answered"] == 0.0


@pytest.mark.parametrize("n,k,want", [(1, 5, 1.0), (3, 2, 1 + 1 / L2(3)), (0, 5, 0.0),
                                      (2, 2, 1 + 1 / L2(3))])
def test_ideal_dcg(n, k, want):
    assert ideal_dcg(n, k) == pytest.approx(want)


@pytest.mark.parametrize("vals,q,want", [
    ([1, 2, 3, 4], 0.5, 2.5), ([1, 2, 3, 4], 0.0, 1), ([1, 2, 3, 4], 1.0, 4),
    ([10], 0.3, 10), ([], 0.5, 0.0), ([0, 10], 0.25, 2.5), ([1, 2, 3, 4, 5], 0.025, 1.1),
])
def test_percentile_matches_numpy_linear(vals, q, want):
    assert percentile(vals, q) == pytest.approx(want)


def test_mean():
    assert mean([1, 2, 3]) == 2 and mean([]) == 0.0


def test_resamples_are_seeded():
    a = resamples(20, 5, 7)
    assert a == resamples(20, 5, 7) and a != resamples(20, 5, 8)
    assert len(a) == 5 and all(len(r) == 20 and max(r) < 20 for r in a)
    assert resamples(0, 5, 1) == []


def test_bootstrap_ci_brackets_the_mean():
    rng = random.Random(1)
    vals = [float(rng.random() < 0.7) for _ in range(200)]
    lo, hi = bootstrap_ci(vals, resamples(200, 400, 3))
    m = mean(vals)
    assert lo < m < hi and hi - lo < 0.2
    se = math.sqrt(m * (1 - m) / 200)
    assert hi - lo == pytest.approx(2 * 1.96 * se, rel=0.25)


def test_bootstrap_of_constant_is_a_point():
    assert bootstrap_ci([1.0] * 30, resamples(30, 50, 1)) == (1.0, 1.0)
    assert bootstrap_ci([0.4], []) == (0.4, 0.4)


def test_paired_diff_identical_is_zero():
    v = [float(i % 3 == 0) for i in range(40)]
    assert paired_diff_ci(v, v, resamples(40, 100, 2)) == (0.0, 0.0, 0.0)


def test_paired_diff_detects_consistent_gain():
    a = [1.0] * 30 + [0.0] * 10
    b = [1.0] * 20 + [0.0] * 20
    d, lo, hi = paired_diff_ci(a, b, resamples(40, 500, 4))
    assert d == pytest.approx(0.25) and lo > 0 and hi <= 0.5


def test_subsample_reindexes():
    idx = [[0, 1, 2, 2], [3, 3, 0, 1]]
    assert subsample(idx, [1, 3]) == [[0], [1, 1, 0]]


def test_ragged_ci():
    vals = [1.0, 0.0, 1.0]
    lo, hi = bootstrap_ci_ragged(vals, [[0, 1], [2], [], [0, 0, 2]])
    assert 0.5 <= lo <= hi <= 1.0
    assert bootstrap_ci_ragged(vals, [[], []]) == (mean(vals), mean(vals))
    assert bootstrap_ci_ragged([], [[0]]) == (0.0, 0.0)
