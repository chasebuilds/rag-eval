"""The synthetic demo: byte-for-byte reproducible, and its planted failures found exactly."""

import json
import tempfile
from dataclasses import replace
from pathlib import Path

import pytest

from rag_eval import cli, config, showcase, synth
from rag_eval.corpus import load
from rag_eval.evaluate import evaluate
from rag_eval.text import contains_span, terms

ROOT = Path(__file__).resolve().parents[1]
DEMO = ROOT / "examples" / "demo"
INPUTS = sorted(p.relative_to(DEMO).as_posix() for p in DEMO.rglob("*")
                if p.is_file() and p.relative_to(DEMO).parts[0] != "out")
OUTPUTS = ["examples/demo/out/report.txt", "examples/demo/out/leaderboard.csv",
           "examples/demo/out/questions.csv", "docs/index.html"]


@pytest.fixture(scope="module")
def regenerated(tmp_path_factory):
    d = tmp_path_factory.mktemp("regen")
    assert cli.main(["demo", str(d / "demo")]) == 0
    return d / "demo"


@pytest.fixture(scope="module")
def rebuilt(tmp_path_factory):
    d = tmp_path_factory.mktemp("rebuild")
    showcase.build(d)
    return d


def test_committed_inputs_are_complete():
    assert len([p for p in INPUTS if p.startswith("docs/")]) == 62
    assert {"questions.jsonl", "rag-eval.toml", "planted.json"} <= set(INPUTS)


@pytest.mark.parametrize("rel", INPUTS)
def test_demo_command_regenerates_byte_for_byte(regenerated, rel):
    assert (regenerated / rel).read_bytes() == (DEMO / rel).read_bytes()


def test_demo_writes_nothing_else(regenerated):
    made = sorted(p.relative_to(regenerated).as_posix() for p in regenerated.rglob("*")
                  if p.is_file())
    assert made == INPUTS


@pytest.mark.parametrize("rel", OUTPUTS)
def test_committed_outputs_match_a_fresh_build(rebuilt, rel):
    assert (rebuilt / rel).read_bytes() == (ROOT / rel).read_bytes()


def test_build_is_deterministic():
    a, b = synth.build(), synth.build()
    assert a.docs == b.docs and a.questions == b.questions and a.planted == b.planted


def test_other_seeds_differ():
    assert synth.build(8).docs != synth.build(7).docs


def test_planted_counts(demo_built):
    assert {k: len(v) for k, v in demo_built.planted.items()} == {
        "vocabulary": 10, "split": 10, "distractor": 6}
    assert len(demo_built.docs) == 62 and len(demo_built.questions) == 150


def test_planted_json_matches(demo_dir, demo_built):
    note = json.loads((demo_dir / "planted.json").read_text(encoding="utf-8"))
    assert note["seed"] == synth.SEED
    for k, v in demo_built.planted.items():
        assert note[k] == v


def test_report_finds_exactly_the_planted_failures(demo_report, demo_built):
    groups = {k: sorted(v) for k, v in demo_report["failures"]["groups"].items() if v}
    assert groups == demo_built.planted


def test_every_planted_miss_is_unanimous(demo_report, demo_built):
    by_id = {m["id"]: m for m in demo_report["failures"]["every_config_misses"]}
    for cause, ids in demo_built.planted.items():
        for qid in ids:
            assert by_id[qid]["causes"] == {cause: 9}, qid


def test_distractors_are_v1_pages(demo_report):
    for m in demo_report["failures"]["every_config_misses"]:
        if m["cause"] == "distractor":
            assert m["distractor"].split("/")[0] in ("legacy-v1", "community", "service-notes")


def test_everything_else_is_answered_somewhere(demo_report, demo_built):
    planted = {i for v in demo_built.planted.values() for i in v}
    for q in demo_report["questions"]:
        assert (q["answered_by"] == 0) == (q["id"] in planted), q["id"]


@pytest.mark.parametrize("i", range(10))
def test_vocabulary_questions_share_no_term(demo_built, i):
    qid = demo_built.planted["vocabulary"][i]
    q = next(x for x in demo_built.questions if x["id"] == qid)
    (slug,) = q["expected_docs"]
    assert not set(terms(q["question"])) & set(terms(demo_built.docs[slug]))


@pytest.mark.parametrize("i", range(10))
def test_split_spans_exist_but_no_chunker_holds_them(demo_built, i):
    qid = demo_built.planted["split"][i]
    q = next(x for x in demo_built.questions if x["id"] == qid)
    (slug,) = q["expected_docs"]
    text = demo_built.docs[slug]
    assert contains_span(text, q["answer"])
    assert not synth.contained(text, q["answer"])
    assert len(q["answer"].split(". ")) == 4


@pytest.mark.parametrize("i", range(6))
def test_distractor_questions_do_share_terms(demo_questions, demo_built, demo_report, i):
    qid = demo_built.planted["distractor"][i]
    assert demo_questions[qid]["overlap"] > demo_report["settings"]["vocab_overlap_max"]


def test_demo_config_matches_synth_chunkers(demo_dir):
    cfg = config.load(demo_dir / "rag-eval.toml")
    assert cfg.chunkers == synth.DEMO_CHUNKERS


def test_questions_file_is_valid(demo_dir):
    qs = load(demo_dir / "docs", demo_dir / "questions.jsonl")
    assert qs.warnings == [] and len(qs.questions) == 150
    assert sum(1 for q in qs.questions if not q.expected_docs) == 3
    assert sum(1 for q in qs.questions if len(q.expected_docs) == 2) == 10


@pytest.mark.parametrize("seed", [1, 2, 3, 4, 5])
def test_planted_failures_hold_for_other_seeds(seed):
    with tempfile.TemporaryDirectory() as tmp:
        b = synth.generate(tmp, seed=seed)
        cfg = replace(config.load(Path(tmp) / "rag-eval.toml"), bootstrap=0)
        rep = evaluate(load(Path(tmp) / "docs", Path(tmp) / "questions.jsonl"), cfg)
    groups = {k: sorted(v) for k, v in rep["failures"]["groups"].items() if v}
    assert groups == b.planted


def test_place_split_gives_up_loudly(monkeypatch):
    import random

    monkeypatch.setattr(synth, "contained", lambda text, span: True)
    with pytest.raises(AssertionError, match="could not place"):
        synth.place_split("T", [(None, "x")], synth.SPLIT[0], ["pad."], random.Random(1))


def test_docs_read_like_docs(demo_built):
    for slug, text in demo_built.docs.items():
        assert text.startswith("# ") and text.endswith("\n") and "\n\n\n" not in text, slug
        assert "{" not in text and "}" not in text, slug
