"""The README states facts the code and the demo report must back up."""

import re
from pathlib import Path

import pytest

from rag_eval import cli

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
REPORT = (ROOT / "examples/demo/out/report.txt").read_text(encoding="utf-8")


def stated_test_count():
    m = re.search(r"The suite has \*\*(\d+)\*\* tests", README)
    assert m, "README states the test count"
    return int(m.group(1))


def test_collected_at_least_the_stated_count(request):
    assert len(request.session.items) >= stated_test_count()


def test_headline_numbers_match_the_report():
    assert "Best at k=5 by answered: fixed-80/20 + bm25  82.7% (95% CI 76.6% to 88.7%)" in REPORT
    assert "`fixed-80/20 + bm25` answers **82.7%** of questions at k=5 (95% CI 76.6% to 88.7%)" \
        in README
    assert "-1.3 [-3.3, +0.0] tie" in REPORT and "CI [-3.3, +0.0]" in README
    for v in ("72.7%", "73.3%", "-9.3", "-10.0"):
        assert v in README
    assert "-10.0 [-15.3, -5.3]" in REPORT and "-9.3 [-14.7, -4.7]" in REPORT


def test_recall_range_matches_the_report():
    recalls = [float(m) for m in re.findall(r"^\d\s+\S.*?\s+[\d.]+%\s+([\d.]+)%", REPORT, re.M)]
    assert len(recalls) == 9
    assert f"Recall@5 is {min(recalls)}% to {max(recalls)}%" in README


def test_miss_counts_match_the_report():
    assert "Questions every config misses at k=5: 26 of 150" in REPORT
    assert "**26 of 150 questions are missed by every config**" in README
    for cause, n in (("Answer split across a chunk boundary", 10), ("Vocabulary mismatch", 10),
                     ("A distractor document outranks the right one", 6)):
        assert f"{cause} ({n})" in REPORT
    assert "10 answers split" in README and "10 vocabulary" in README and "6 distractor" in README


def test_wrong_chunk_claim_matches_the_demo(demo_report):
    counts = {c["id"]: 0 for c in demo_report["configs"]}
    for q in demo_report["questions"]:
        for cid, res in q["results"].items():
            counts[cid] += res.get("cause") == "wrong_chunk"
    fixed = {n for cid, n in counts.items() if cid.startswith("fixed-80/20")}
    rest = [n for cid, n in counts.items() if not cid.startswith("fixed-80/20")]
    assert fixed == {0}
    flat = " ".join(README.split())
    assert f"{min(rest)} to {max(rest)} wrong-chunk misses per config" in flat


def test_demo_size_matches():
    assert REPORT.startswith("rag-eval 0.1.0: 62 docs, 150 questions, 3 chunkers x 3 retrievers")
    assert "62 synthetic espresso-machine docs, 150 questions, 3 chunkers x 3 retrievers" in README


def test_sample_question_line_is_real():
    first = (ROOT / "examples/demo/questions.jsonl").read_text(encoding="utf-8").splitlines()[0]
    assert f"```json\n{first}\n```" in README


def test_relative_links_exist():
    for target in re.findall(r"\]\(([^)#]+)\)", README):
        if not target.startswith("http"):
            assert (ROOT / target).exists(), target


def test_every_screenshot_is_linked():
    for p in (ROOT / "docs/media").glob("*.png"):
        if p.name != "og.png":
            assert f"docs/media/{p.name}" in README, p.name
    assert "docs/media/hero.gif" in README


def option_strings(sub):
    parser = cli.build_parser()
    action = next(a for a in parser._actions if a.dest == "cmd")
    return {o for a in action.choices[sub]._actions for o in a.option_strings}


@pytest.mark.parametrize("flag", sorted(set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", README))))
def test_flags_in_readme_exist(flag):
    known = option_strings("compare") | option_strings("chunks") | option_strings("demo")
    assert flag in known | {"--version"}, flag


@pytest.mark.parametrize("cmd", ["compare", "eval", "chunks", "demo"])
def test_commands_are_documented(cmd):
    assert f"rag-eval {cmd} " in README


def test_metric_and_cause_tables_cover_everything():
    from rag_eval.evaluate import CAUSES
    from rag_eval.metrics import METRICS

    names = {"recall": "recall@k", "precision": "precision@k", "mrr": "MRR", "ndcg": "nDCG@k",
             "hit": "hit rate", "span": "span coverage", "answered": "answered"}
    for m in METRICS:
        assert f"| {names[m]} |" in README, m
    for c in CAUSES:
        assert f"| {c.replace('_', ' ')} |" in README, c


def test_synthetic_note_and_no_published_package_claim():
    assert "**All data in this repo is synthetic.**" in README
    assert "pip install rag-eval" not in README
