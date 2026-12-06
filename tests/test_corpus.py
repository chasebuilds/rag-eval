"""Loading documents and questions, and the checks on them."""

import json

import pytest

from rag_eval.corpus import (
    Doc,
    InputError,
    Question,
    check,
    load,
    load_docs,
    load_questions,
    relevant_docs,
    title_of,
)


def write(p, text, encoding="utf-8"):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(text.encode(encoding))
    return p


def qfile(tmp_path, rows):
    lines = [r if isinstance(r, str) else json.dumps(r) for r in rows]
    return write(tmp_path / "q.jsonl", "\n".join(lines) + "\n")


def test_doc_ids_are_relative_posix_without_suffix(tmp_path):
    write(tmp_path / "d" / "manual" / "a.md", "# A\n\ntext")
    write(tmp_path / "d" / "b.txt", "plain")
    write(tmp_path / "d" / "skip.pdf", "x")
    write(tmp_path / "d" / ".hidden" / "c.md", "x")
    docs = load_docs(tmp_path / "d")
    assert [d.id for d in docs] == ["b", "manual/a"]
    assert docs[1].title == "A" and docs[0].title == "b"


def test_crlf_and_bom_are_normalized(tmp_path):
    write(tmp_path / "d" / "a.md", "﻿# T\r\n\r\nline\r\n")
    (d,) = load_docs(tmp_path / "d")
    assert d.text == "# T\n\nline\n"


def test_non_utf8_doc_is_an_input_error(tmp_path):
    (tmp_path / "d").mkdir()
    (tmp_path / "d" / "a.md").write_bytes(b"\xff\xfe\xfa bad")
    with pytest.raises(InputError, match="not UTF-8"):
        load_docs(tmp_path / "d")


def test_same_id_twice_is_an_error(tmp_path):
    write(tmp_path / "d" / "a.md", "x")
    write(tmp_path / "d" / "a.txt", "y")
    with pytest.raises(InputError, match="same doc id"):
        load_docs(tmp_path / "d")


@pytest.mark.parametrize("make", ["missing", "empty"])
def test_no_docs(tmp_path, make):
    if make == "empty":
        (tmp_path / "d").mkdir()
    with pytest.raises(InputError):
        load_docs(tmp_path / "d")


@pytest.mark.parametrize("text,want", [
    ("# Title\n\nbody", "Title"), ("\n\n## Sub\n", "Sub"), ("body first\n# Later", "id"),
    ("#\n", "id"), ("", "id"),
])
def test_title_of(text, want):
    assert title_of("id", text) == want


def test_questions_parse_all_fields(tmp_path):
    p = qfile(tmp_path, [
        {"id": "a", "question": " Q1? ", "expected_docs": ["x.md", "y"], "answer": "s",
         "tags": ["t"]},
        {"question": "Q2", "expected_doc": "z"},
        {"question": "Q3", "expected_answer": "span"},
        "",
        "// a comment",
        {"id": 7, "question": "Q4", "answer": "s"},
    ])
    qs = load_questions(p)
    assert [q.id for q in qs] == ["a", "q002", "q003", "7"]
    assert qs[0] == Question("a", "Q1?", ("x", "y"), "s", ("t",))
    assert qs[1].expected_docs == ("z",) and qs[2].answer == "span"


@pytest.mark.parametrize("row,msg", [
    ("not json", "not JSON"),
    ('["list"]', "JSON object"),
    ({"expected_docs": ["a"]}, "missing"),
    ({"question": "  ", "answer": "a"}, "missing"),
    ({"question": "q"}, "expected_docs, answer, or both"),
    ({"question": "q", "expected_docs": [1]}, "list of strings"),
    ({"question": "q", "expected_docs": [""]}, "list of strings"),
    ({"question": "q", "answer": ""}, "non-empty"),
    ({"question": "q", "answer": 5}, "non-empty"),
    ({"question": "q", "answer": "a", "tags": 3}, "tags"),
    ({"question": "q", "answer": "a", "id": [1]}, "id must be"),
])
def test_bad_question_rows(tmp_path, row, msg):
    p = qfile(tmp_path, [row])
    with pytest.raises(InputError, match=msg):
        load_questions(p)


def test_bad_row_names_the_line(tmp_path):
    p = qfile(tmp_path, [{"question": "ok", "answer": "a"}, "{broken"])
    with pytest.raises(InputError, match=r"q\.jsonl:2"):
        load_questions(p)


def test_duplicate_ids(tmp_path):
    p = qfile(tmp_path, [{"id": "x", "question": "a", "answer": "a"},
                         {"id": "x", "question": "b", "answer": "b"}])
    with pytest.raises(InputError, match="duplicate"):
        load_questions(p)


@pytest.mark.parametrize("rows", [[], ["", "  "], ["// only comments"]])
def test_empty_question_file(tmp_path, rows):
    p = write(tmp_path / "q.jsonl", "\n".join(rows) + "\n")
    with pytest.raises(InputError, match="no questions"):
        load_questions(p)


def test_missing_question_file(tmp_path):
    with pytest.raises(InputError, match="not found"):
        load_questions(tmp_path / "nope.jsonl")


DOCS = [Doc("a", "a", "Descale every 60 litres."), Doc("b", "b", "Backflush weekly.")]


def test_relevant_docs_from_span_when_no_ids():
    assert relevant_docs(Question("1", "q", (), "every 60 litres"), DOCS) == ("a",)
    assert relevant_docs(Question("1", "q", ("b",), "every 60"), DOCS) == ("b",)


def test_check_unknown_doc_is_an_error():
    with pytest.raises(InputError, match="unknown doc id 'c'"):
        check(DOCS, [Question("1", "q", ("c",))])


def test_check_warns_on_missing_span():
    w = check(DOCS, [Question("1", "q", ("b",), "every 60 litres"),
                     Question("2", "q", (), "nowhere at all")])
    assert any("1: answer span not found in its expected docs" in x for x in w)
    assert any("2: answer span not found in any doc" in x for x in w)
    assert any("2: no relevant doc" in x for x in w)


def test_load_ties_it_together(tmp_path):
    write(tmp_path / "d" / "a.md", "Descale every 60 litres.")
    p = qfile(tmp_path, [{"question": "q", "answer": "every 60 litres"}])
    c = load(tmp_path / "d", p)
    assert c.warnings == [] and c.index == {"a": 0} and c.doc("a").text.startswith("Descale")
