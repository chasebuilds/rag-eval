"""Text, JSON and CSV renderings of the demo report."""

import csv
import io
import json

from rag_eval import outputs
from rag_eval.metrics import METRICS


def test_json_round_trips(demo_report):
    text = outputs.dump_json(demo_report)
    assert text.endswith("\n") and "\n" not in text[:-1]
    assert json.loads(text) == demo_report


def test_text_lists_every_config_in_rank_order(demo_report):
    t = outputs.text(demo_report)
    pos = [t.index(r["config"] + " ") for r in demo_report["ranking"]]
    assert pos == sorted(pos)
    assert t.startswith(f"rag-eval {demo_report['tool']['version']}: 62 docs, 150 questions")
    assert "Questions every config misses at k=5: 26 of 150" in t


def test_text_names_distractors(demo_report):
    t = outputs.text(demo_report)
    for m in demo_report["failures"]["every_config_misses"]:
        if m["cause"] == "distractor":
            assert f"[outranked by {m['distractor']}]" in t


def test_text_truncates_long_groups(demo_report):
    t = outputs.text(demo_report, limit=3)
    assert "... and 7 more" in t


def test_headline(demo_report):
    h = outputs.headline(demo_report)
    assert h["best"] == demo_report["ranking"][0]["config"]
    assert h["misses"] == 26 and h["groups"] == {"split": 10, "vocabulary": 10, "distractor": 6}
    assert h["configs"] == 9 and 1 <= h["tied"] <= 9


def test_leaderboard_csv(demo_report):
    rows = list(csv.DictReader(io.StringIO(outputs.leaderboard_csv(demo_report))))
    assert len(rows) == 9 * 4
    assert set(rows[0]) >= {"rank", "config", "k"} | {f"{m}_lo" for m in METRICS}
    for r in rows:
        for m in METRICS:
            assert float(r[f"{m}_lo"]) <= float(r[m]) <= float(r[f"{m}_hi"])
    assert rows[0]["rank"] == "1"


def test_questions_csv(demo_report):
    rows = list(csv.DictReader(io.StringIO(outputs.questions_csv(demo_report))))
    assert len(rows) == 150
    missed = [r for r in rows if r["every_config_misses"]]
    assert len(missed) == 26
    for r in missed:
        assert r["answered_by"] == "0"
    ids = [c["id"] for c in demo_report["configs"]]
    assert all(r[ids[0]] in ("answered", "split", "wrong_chunk", "vocabulary", "distractor")
               for r in rows)


def test_pct():
    assert outputs.pct(0.8267) == "82.7%" and outputs.pct(0) == "0.0%"


def test_table_alignment():
    lines = outputs.table([["a", "num"], ["long", "1"]], {1})
    assert lines == ["a     num", "----  ---", "long    1"]
