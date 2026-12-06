"""The grid runner and the failure causes, on corpora small enough to reason about."""

import pytest
from helpers import doc, q, run

from rag_eval.chunking import Chunk, ChunkerSpec
from rag_eval.evaluate import CAUSES, classify, overlap, verdict
from rag_eval.retrieval import RetrieverSpec

DOCS = [
    doc("descale", "# Descaling\n\nDescale the machine every 60 litres of water."),
    doc("steam", "# Steam\n\nPurge the steam wand for two seconds after use."),
    doc("filter", "# Filter\n\nReplace the filter cartridge every six months."),
]
ONE = {"chunkers": (ChunkerSpec("paragraph"),), "retrievers": (RetrieverSpec("bm25"),),
       "ks": (1, 3)}


def test_report_shape():
    rep = run(DOCS, [q("a", "How often do I descale?", ("descale",), "every 60 litres")], **ONE)
    assert rep["tool"]["name"] == "rag-eval"
    assert rep["input"]["docs"] == 3 and rep["input"]["questions"] == 1
    assert [c["id"] for c in rep["configs"]] == ["paragraph + bm25"]
    (row,) = rep["questions"]
    assert row["answered_by"] == 1 and row["overlap"] == pytest.approx(0.5)
    res = row["results"]["paragraph + bm25"]
    assert res["m"]["1"]["answered"] == 1.0 and "cause" not in res
    assert rep["ranking"][0]["tied"] is True and rep["failures"]["every_config_misses"] == []
    assert rep["chunkers"][0]["ranges"][0] == [0, 0, len(DOCS[0].text)]


def test_metrics_carry_intervals():
    qs = [q(str(i), t, (d,)) for i, (t, d) in enumerate([
        ("descale water", "descale"), ("steam wand", "steam"), ("filter cartridge", "filter"),
        ("steam purge", "steam"), ("litres", "descale")])]
    rep = run(DOCS, qs, **ONE)
    m = rep["configs"][0]["metrics"]["3"]["recall"]
    assert m["lo"] <= m["mean"] <= m["hi"] and m["n"] == 5
    assert rep["configs"][0]["metrics"]["3"]["span"]["n"] == 0


def test_vocabulary_miss():
    rep = run(DOCS, [q("v", "When do I swap the rubber ring?", ("filter",))], **ONE)
    (m,) = rep["failures"]["every_config_misses"]
    assert m["cause"] == "vocabulary" and rep["questions"][0]["overlap"] == 0


def test_distractor_miss_names_the_winner():
    docs = [doc("filter", "Swap the cartridge every six months."),
            doc("old", "Old model: replace the filter cartridge. The filter cartridge on the "
                       "old model needs a filter cartridge replace step.")]
    question = q("d", "replace filter cartridge", ("filter",))
    rep = run(docs, [question], **(ONE | {"ks": (1,), "primary_k": 1,
                                          "vocab_overlap_max": 0.2}))
    (m,) = rep["failures"]["every_config_misses"]
    assert m["cause"] == "distractor" and m["distractor"] == "old"


def test_split_miss():
    text = "# Proc\n\nFirst do this. Then do that.\n\nNext do more. Finally rinse."
    docs = [doc("proc", text), doc("other", "Unrelated words entirely.")]
    span = "Then do that. Next do more."
    rep = run(docs, [q("s", "proc procedure", ("proc",), span)], **ONE)
    (m,) = rep["failures"]["every_config_misses"]
    assert m["cause"] == "split" and rep["chunkers"][0]["split_spans"] == 1


def test_wrong_chunk_miss():
    text = "# Steam\n\nSteam wand steam wand steam wand.\n\nThe tip has two holes."
    docs = [doc("steam", text)]
    rep = run(docs, [q("w", "steam wand tip", ("steam",), "two holes")],
              **(ONE | {"ks": (1,), "primary_k": 1}))
    (m,) = rep["failures"]["every_config_misses"]
    assert m["cause"] == "wrong_chunk"


def test_span_only_question_finds_its_doc():
    rep = run(DOCS, [q("s", "steam purge seconds", (), "two seconds")], **ONE)
    assert rep["questions"][0]["relevant"] == ["steam"]
    assert rep["questions"][0]["answered_by"] == 1


def test_grid_and_ranking_order():
    qs = [q("a", "descale litres", ("descale",)), q("b", "steam wand", ("steam",))]
    rep = run(DOCS, qs, chunkers=(ChunkerSpec("paragraph"), ChunkerSpec("sentence")),
              retrievers=(RetrieverSpec("bm25"), RetrieverSpec("tfidf"),
                          RetrieverSpec("hybrid")), ks=(1, 2))
    assert len(rep["configs"]) == 6
    assert [r["rank"] for r in rep["ranking"]] == list(range(1, 7))
    vals = [r["value"] for r in rep["ranking"]]
    assert vals == sorted(vals, reverse=True)


def test_deterministic():
    qs = [q("a", "descale litres", ("descale",), "every 60 litres"),
          q("b", "rubber ring", ("filter",))]
    assert run(DOCS, qs) == run(DOCS, qs)


def test_no_bootstrap_means_point_intervals():
    rep = run(DOCS, [q("a", "descale", ("descale",))], **(ONE | {"bootstrap": 0}))
    m = rep["configs"][0]["metrics"]["1"]["hit"]
    assert m["lo"] == m["mean"] == m["hi"]
    assert rep["ranking"][0]["delta_lo"] == 0.0


def test_embed_retriever_through_evaluate():
    def emb(texts):
        return [[float("steam" in t.lower()), float("descale" in t.lower()), 1.0] for t in texts]

    from helpers import corpus

    from rag_eval.config import Config
    from rag_eval.evaluate import evaluate

    cfg = Config(chunkers=(ChunkerSpec("paragraph"),),
                 retrievers=(RetrieverSpec("embed"), RetrieverSpec("hybrid", of=("bm25",
                                                                                "embed"))),
                 ks=(1,), bootstrap=10)
    rep = evaluate(corpus(DOCS, [q("a", "steam please", ("steam",))]), cfg, emb)
    assert [c["id"] for c in rep["configs"]] == ["paragraph + embed", "paragraph + hybrid"]
    assert rep["questions"][0]["answered_by"] == 2


@pytest.mark.parametrize("q_text,pool,want", [
    ("descale water", {"descale", "water"}, 1.0),
    ("descale water", {"descale"}, 0.5),
    ("the of", {"x"}, 0.0),
    ("rubber ring swap", set(), 0.0),
])
def test_overlap(q_text, pool, want):
    assert overlap(q_text, pool) == want


CH = [Chunk("a#0", 0, 0, 1, "a"), Chunk("b#0", 1, 0, 1, "b")]


@pytest.mark.parametrize("ranked,span_ok,span_in_doc,vocab,want", [
    ([0], set(), True, 1.0, ("split", None)),
    ([0], {5}, True, 1.0, ("wrong_chunk", None)),
    ([0], None, False, 1.0, ("wrong_chunk", None)),
    ([0], set(), False, 1.0, ("wrong_chunk", None)),
    ([1], None, False, 0.2, ("vocabulary", None)),
    ([1], None, False, 0.9, ("distractor", "b")),
    ([], None, False, 0.9, ("vocabulary", None)),
])
def test_classify(ranked, span_ok, span_in_doc, vocab, want):
    assert classify(ranked, CH, ["a", "b"], {"a"}, 1, span_ok, span_in_doc, vocab, 0.34) == want


@pytest.mark.parametrize("causes,want", [
    ({"x": "split"}, "split"),
    ({"x": "distractor", "y": "vocabulary"}, "vocabulary"),
    ({"x": "distractor", "y": "distractor", "z": "split"}, "distractor"),
    ({"x": "wrong_chunk", "y": "split"}, "split"),
])
def test_verdict(causes, want):
    assert verdict(causes) == want


def test_cause_order_is_documented():
    assert CAUSES == ("split", "wrong_chunk", "vocabulary", "distractor")


def test_rank_by_span_pairs_only_questions_with_a_span():
    # two span questions both configs see, plus span-less questions that would dilute the
    # difference if they were scored as 0
    qs = [q("s1", "descale water litres", ("descale",), "every 60 litres"),
          q("s2", "steam wand purge", ("steam",), "two seconds after use")]
    qs += [q(f"n{i}", "filter cartridge", ("filter",)) for i in range(6)]
    two = ONE | {"chunkers": (ChunkerSpec("paragraph"), ChunkerSpec("fixed", size=3,
                                                                     overlap=0)),
                 "rank_by": "span"}
    rep = run(DOCS, qs, **two)
    means = {c["id"]: c["metrics"]["3"]["span"]["mean"] for c in rep["configs"]}
    best, other = rep["ranking"]
    assert best["value"] == means[best["config"]] == 1.0
    assert other["delta"] == pytest.approx(means[other["config"]] - 1.0)
    assert other["delta_lo"] <= other["delta"] <= other["delta_hi"] <= 0
