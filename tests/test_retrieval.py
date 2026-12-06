"""Retrievers against hand-computed scores, plus fusion and the embedding path."""

import math

import pytest

from rag_eval.chunking import Chunk
from rag_eval.corpus import InputError
from rag_eval.retrieval import (
    BM25,
    Dense,
    Hybrid,
    Index,
    RetrieverSpec,
    TfIdf,
    build,
    rrf,
    spec_from,
    top,
    unit,
)


def chunks(*texts):
    return [Chunk(f"d{i}#0", i, 0, len(t), t) for i, t in enumerate(texts)]


C = chunks("apple banana", "apple apple cherry", "banana")


def test_index_counts():
    ix = Index.build(C)
    assert ix.n == 3 and ix.lengths == [2, 3, 1]
    assert ix.postings["apple"] == [(0, 1), (1, 2)]
    assert ix.df("banana") == 2 and ix.df("zzz") == 0


def test_bm25_matches_hand_computation():
    bm = BM25(Index.build(C))
    idf = math.log(1 + (3 - 2 + 0.5) / (2 + 0.5))
    s = bm.scores("apple")
    assert s[0] == pytest.approx(idf * 1 * 2.2 / (1 + 1.2 * (0.25 + 0.75 * 2 / 2)))
    assert s[1] == pytest.approx(idf * 2 * 2.2 / (2 + 1.2 * (0.25 + 0.75 * 3 / 2)))
    assert 2 not in s


@pytest.mark.parametrize("k1,b", [(0.0, 0.75), (1.2, 0.0), (2.0, 1.0), (0.9, 0.4)])
def test_bm25_parameters(k1, b):
    bm = BM25(Index.build(C), k1, b)
    idf = math.log(1 + 1.5 / 2.5)
    want = idf * 2 * (k1 + 1) / (2 + k1 * (1 - b + b * 3 / 2))
    assert bm.scores("apple")[1] == pytest.approx(want)


def test_bm25_idf_never_negative():
    common = chunks(*["word"] * 10)
    assert BM25(Index.build(common)).idf("word") > 0


def test_bm25_repeated_query_terms_count_once():
    bm = BM25(Index.build(C))
    assert bm.scores("apple apple apple") == bm.scores("apple")


def test_tfidf_cosine_by_hand():
    tf = TfIdf(Index.build(C))
    idf = {t: math.log(4 / (df + 1)) + 1 for t, df in (("apple", 2), ("banana", 2),
                                                      ("cherry", 1))}
    v1 = {"apple": (1 + math.log(2)) * idf["apple"], "cherry": idf["cherry"]}
    q = {"apple": idf["apple"]}
    dot = q["apple"] * v1["apple"]
    want = dot / (math.sqrt(sum(x * x for x in v1.values())) * idf["apple"])
    assert tf.scores("apple")[1] == pytest.approx(want)
    assert tf.scores("banana")[2] == pytest.approx(1.0)


def test_tfidf_scores_are_cosines():
    tf = TfIdf(Index.build(C))
    for q in ("apple", "banana cherry", "apple banana cherry"):
        assert all(0 < v <= 1 + 1e-9 for v in tf.scores(q).values())


def test_empty_query_returns_nothing():
    for r in (BM25(Index.build(C)), TfIdf(Index.build(C))):
        assert r.search_all(["the of and", ""], 5) == [[], []]


def test_top_sorts_by_score_then_index_and_drops_zero():
    assert top({3: 1.0, 1: 1.0, 2: 5.0, 0: 0.0}, 10) == [(2, 5.0), (1, 1.0), (3, 1.0)]
    assert top({1: 1.0, 2: 2.0}, 1) == [(2, 2.0)]


def test_search_depth_and_order():
    bm = BM25(Index.build(C))
    (r,) = bm.search_all(["apple banana"], 2)
    assert len(r) == 2 and r[0][1] >= r[1][1]


def test_rrf_by_hand():
    a = [(0, 9.0), (1, 5.0)]
    b = [(1, 3.0), (2, 1.0)]
    got = dict(rrf([a, b], 60, 10))
    assert got[1] == pytest.approx(1 / 62 + 1 / 61)
    assert got[0] == pytest.approx(1 / 61) and got[2] == pytest.approx(1 / 62)
    assert rrf([a, b], 60, 1)[0][0] == 1


def test_hybrid_fuses_parts():
    ix = Index.build(C)
    h = Hybrid([BM25(ix), TfIdf(ix)], 60)
    (r,) = h.search_all(["apple"], 5)
    assert [i for i, _ in r] == [1, 0] or [i for i, _ in r] == [0, 1]
    assert all(s > 0 for _, s in r)


def fake_embed(texts):
    vocab = ["apple", "banana", "cherry"]
    return [[t.count(w) + 0.0 for w in vocab] for t in texts]


def test_dense_cosine():
    d = Dense.build(C, fake_embed)
    (r,) = d.search_all(["cherry"], 3)
    assert r[0][0] == 1
    assert unit([3.0, 4.0]) == [0.6, 0.8] and unit([0.0, 0.0]) == [0.0, 0.0]


def test_dense_vector_count_mismatch():
    with pytest.raises(InputError, match="returned 1 vectors"):
        Dense.build(C, lambda texts: [[1.0]])


def test_dense_dimension_mismatch():
    calls = []

    def emb(texts):
        calls.append(len(texts))
        return [[1.0, 0.0]] * len(texts) if len(calls) == 1 else [[1.0]] * len(texts)

    d = Dense.build(C, emb)
    with pytest.raises(InputError, match="differ in length"):
        d.search_all(["q"], 3)


def test_build_each_kind():
    assert isinstance(build(RetrieverSpec("bm25", k1=0.5), C), BM25)
    assert isinstance(build(RetrieverSpec("tfidf"), C), TfIdf)
    assert isinstance(build(RetrieverSpec("embed"), C, embed=fake_embed), Dense)
    h = build(RetrieverSpec("hybrid", of=("bm25", "embed")), C, embed=fake_embed)
    assert isinstance(h, Hybrid) and isinstance(h.parts[1], Dense)


def test_build_embed_without_url():
    with pytest.raises(InputError, match="--embed-url"):
        build(RetrieverSpec("embed"), C)


def test_hybrid_reuses_built_parts():
    calls = []

    def emb(texts):
        calls.append(len(texts))
        return fake_embed(texts)

    built = {}
    named = {"embed": RetrieverSpec("embed")}
    d = build(RetrieverSpec("embed"), C, embed=emb, named=named, built=built)
    built["embed"] = d
    build(RetrieverSpec("hybrid", of=("bm25", "embed")), C, embed=emb, named=named,
          built=built)
    assert calls == [3]


@pytest.mark.parametrize("of", [("bm25", "nope"), ("bm25", "hybrid")])
def test_hybrid_unknown_part(of):
    named = {"hybrid": RetrieverSpec("hybrid")}
    with pytest.raises(InputError, match="unknown part"):
        build(RetrieverSpec("hybrid", of=of), C, named=named)


def test_hybrid_named_parts():
    named = {"soft": RetrieverSpec("bm25", k1=0.2, name="soft")}
    h = build(RetrieverSpec("hybrid", of=("soft", "tfidf")), C, named=named)
    assert isinstance(h, Hybrid) and h.parts[0].k1 == 0.2


@pytest.mark.parametrize("obj,msg", [
    ({"kind": "dense"}, "kind must be"),
    ({"kind": "bm25", "k1": "1"}, "number"),
    ({"kind": "bm25", "k1": True}, "number"),
    ({"kind": "bm25", "b": 1.5}, "between 0 and 1"),
    ({"kind": "bm25", "k1": -1}, "k1 must be"),
    ({"kind": "bm25", "of": ["a", "b"]}, "unknown key"),
    ({"kind": "hybrid", "of": ["bm25"]}, "at least two"),
    ({"kind": "hybrid", "of": "bm25"}, "at least two"),
    ({"kind": "hybrid", "rrf_k": 0}, "positive"),
    ({"kind": "tfidf", "k1": 1.0}, "unknown key"),
    ({"kind": "tfidf", "name": 1}, "name must be"),
])
def test_spec_errors(obj, msg):
    with pytest.raises(InputError, match=msg):
        spec_from(obj)


def test_spec_valid():
    s = spec_from({"kind": "hybrid", "of": ["bm25", "embed"], "rrf_k": 30, "name": "h2"})
    assert s.of == ("bm25", "embed") and s.rrf_k == 30 and s.label == "h2"
    assert s.params() == {"of": ["bm25", "embed"], "rrf_k": 30}
    assert spec_from({"kind": "bm25", "k1": 2}).params() == {"k1": 2.0, "b": 0.75}
    assert spec_from({"kind": "tfidf"}).params() == {}
