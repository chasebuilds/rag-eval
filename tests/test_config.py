"""The TOML config and the command-line narrowing of the grid."""

import pytest

from rag_eval import config
from rag_eval.chunking import ChunkerSpec
from rag_eval.config import Config, from_dict, subset, validate, with_embedding, without_embedding
from rag_eval.corpus import InputError
from rag_eval.retrieval import RetrieverSpec


def toml(tmp_path, body):
    p = tmp_path / "c.toml"
    p.write_text(body, encoding="utf-8")
    return config.load(p)


def test_defaults():
    c = config.load(None)
    assert [s.label for s in c.chunkers] == ["fixed-120/20", "paragraph", "sentence-3/2"]
    assert [s.label for s in c.retrievers] == ["bm25", "tfidf", "hybrid"]
    assert c.ks == (1, 3, 5, 10) and c.primary_k == 5 and c.rank_by == "answered"
    assert c.depth == 10 and c.bootstrap == 1000


def test_full_file(tmp_path):
    c = toml(tmp_path, """
[eval]
k = [10, 2]
primary_k = 2
rank_by = "mrr"
bootstrap = 0
seed = 3
ci_level = 0.9
vocab_overlap_max = 0.5

[[chunker]]
kind = "fixed"
size = 64
overlap = 8

[[retriever]]
kind = "bm25"
k1 = 0.9
b = 0.4

[[retriever]]
kind = "hybrid"
of = ["bm25", "tfidf"]
rrf_k = 10

[embed]
model = "m"
batch = 4
""")
    assert c.ks == (2, 10) and c.primary_k == 2 and c.rank_by == "mrr"
    assert (c.bootstrap, c.seed, c.ci_level, c.vocab_overlap_max) == (0, 3, 0.9, 0.5)
    assert c.chunkers == (ChunkerSpec("fixed", size=64, overlap=8),)
    assert c.retrievers[0].k1 == 0.9 and c.retrievers[1].rrf_k == 10
    assert (c.embed_model, c.embed_batch) == ("m", 4)
    assert c.settings()["k"] == [2, 10]


def test_single_k_and_default_primary(tmp_path):
    assert toml(tmp_path, "[eval]\nk = 3\n").ks == (3,)
    c = toml(tmp_path, "[eval]\nk = [1, 20]\n")
    assert c.primary_k == 20
    c = toml(tmp_path, "[eval]\nk = [5, 20]\n")
    assert c.primary_k == 5


def test_primary_k_is_added_to_ks(tmp_path):
    c = toml(tmp_path, "[eval]\nk = [1, 3]\nprimary_k = 7\n")
    assert c.ks == (1, 3, 7)


@pytest.mark.parametrize("body,msg", [
    ("[evaluation]\n", "unknown table"),
    ("eval = 3\n", "must be a table"),
    ("[eval]\nkk = 1\n", "unknown key eval.kk"),
    ("[eval]\nk = []\n", "eval.k"),
    ("[eval]\nk = [0]\n", "at least 1"),
    ("[eval]\nk = ['a']\n", "integer"),
    ("[eval]\nprimary_k = 0\n", "at least 1"),
    ("[eval]\nrank_by = 'f1'\n", "rank_by"),
    ("[eval]\nbootstrap = -1\n", "at least 0"),
    ("[eval]\nci_level = 1.5\n", "ci_level"),
    ("[eval]\nci_level = 'x'\n", "number"),
    ("[eval]\nvocab_overlap_max = 2\n", "vocab_overlap_max"),
    ("chunker = 3\n", r"use \[\[chunker\]\] tables"),
    ("[[chunker]]\nkind = 'x'\n", "kind must be"),
    ("[[retriever]]\nkind = 'x'\n", "kind must be"),
    ("[embed]\nmodel = ''\n", "embed.model"),
    ("[embed]\nurl = 'http://localhost'\n", "unknown key embed.url"),
    ("[embed]\nbatch = 0\n", "at least 1"),
    ("embed = 1\n", "must be a table"),
    ("[[chunker]]\nkind = 'paragraph'\n[[chunker]]\nkind = 'paragraph'\n", "both named"),
    ("this is not toml", "not valid TOML"),
])
def test_bad_files(tmp_path, body, msg):
    with pytest.raises(InputError, match=msg):
        toml(tmp_path, body)


def test_missing_file(tmp_path):
    with pytest.raises(InputError, match="not found"):
        config.load(tmp_path / "x.toml")


@pytest.mark.parametrize("kw,msg", [
    ({"chunkers": ()}, "one chunker"), ({"retrievers": ()}, "one retriever"),
    ({"ks": ()}, "cutoffs"),
])
def test_validate(kw, msg):
    with pytest.raises(InputError, match=msg):
        validate(Config(**kw))


def test_two_named_chunkers_of_one_kind():
    c = from_dict({"chunker": [{"kind": "fixed", "size": 50, "overlap": 0},
                               {"kind": "fixed", "size": 100, "overlap": 0}]})
    assert [s.label for s in c.chunkers] == ["fixed-50/0", "fixed-100/0"]


def test_with_embedding_adds_two():
    c = with_embedding(Config())
    assert [r.label for r in c.retrievers][-2:] == ["embed", "hybrid-embed"]
    assert c.retrievers[-1].of == ("bm25", "embed")
    assert with_embedding(c) == c


def test_without_embedding_drops_and_notes():
    c = Config(retrievers=(RetrieverSpec("bm25"), RetrieverSpec("embed"),
                           RetrieverSpec("hybrid", of=("bm25", "embed"))))
    d = without_embedding(c)
    assert [r.label for r in d.retrievers] == ["bm25"] and "2 embedding" in d.notes[0]
    assert without_embedding(Config()) == Config()
    with pytest.raises(InputError, match="--embed-url"):
        without_embedding(Config(retrievers=(RetrieverSpec("embed"),)))


def test_embedding_parts_are_matched_by_label_too():
    dense = RetrieverSpec("embed", name="dense")
    mix = RetrieverSpec("hybrid", of=("bm25", "dense"), name="mix")
    c = Config(retrievers=(RetrieverSpec("bm25"), dense, mix))
    assert [r.label for r in without_embedding(c).retrievers] == ["bm25"]
    assert with_embedding(c) == c


@pytest.mark.parametrize("names,want", [
    (["paragraph"], ["paragraph"]),
    (["fixed", "sentence"], ["fixed-120/20", "sentence-3/2"]),
    (["sentence-3/2"], ["sentence-3/2"]),
    (["paragraph", "paragraph"], ["paragraph"]),
])
def test_subset_chunkers(names, want):
    assert [s.label for s in subset(Config(), names, None, None).chunkers] == want


def test_subset_adds_a_kind_the_config_lacks():
    c = Config(chunkers=(ChunkerSpec("paragraph"),))
    assert [s.label for s in subset(c, ["sentence"], None, None).chunkers] == ["sentence-3/2"]
    r = Config(retrievers=(RetrieverSpec("bm25"),))
    assert [s.label for s in subset(r, None, ["tfidf"], None).retrievers] == ["tfidf"]


@pytest.mark.parametrize("ch,rt", [(["nope"], None), (None, ["nope"])])
def test_subset_unknown(ch, rt):
    with pytest.raises(InputError, match="no (chunker|retriever) named"):
        subset(Config(), ch, rt, None)


@pytest.mark.parametrize("ks,primary", [([3], 3), ([1, 5], 5), ([2, 8], 8), ([5, 10], 5)])
def test_subset_ks(ks, primary):
    c = subset(Config(), None, None, ks)
    assert c.ks == tuple(sorted(ks)) and c.primary_k == primary
