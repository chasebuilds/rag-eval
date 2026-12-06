"""Load the inputs: a folder of .md/.txt documents and a JSONL file of questions.

A document's id is its path relative to the folder, with forward slashes and without the
extension: `manual/descaling.md` is `manual/descaling`. Questions name expected documents by
that id, give an expected answer span, or both.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

from .text import contains_span

SUFFIXES = (".md", ".txt")


class InputError(ValueError):
    """Bad input: the CLI prints it and exits 2."""


@dataclass(frozen=True)
class Doc:
    id: str
    title: str
    text: str


@dataclass(frozen=True)
class Question:
    id: str
    question: str
    expected_docs: tuple[str, ...] = ()
    answer: str | None = None
    tags: tuple[str, ...] = ()


@dataclass
class Corpus:
    docs: list[Doc]
    questions: list[Question]
    warnings: list[str] = field(default_factory=list)

    def doc(self, doc_id: str) -> Doc:
        return self.docs[self.index[doc_id]]

    @cached_property
    def index(self) -> dict[str, int]:
        return {d.id: i for i, d in enumerate(self.docs)}


def title_of(doc_id: str, text: str) -> str:
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#"):
            return s.lstrip("#").strip() or doc_id
        if s:
            break
    return doc_id


def load_docs(folder: str | Path) -> list[Doc]:
    root = Path(folder)
    if not root.is_dir():
        raise InputError(f"docs folder not found: {root}")
    docs = []
    for p in sorted(root.rglob("*"), key=lambda q: q.relative_to(root).as_posix()):
        if not p.is_file() or p.suffix.lower() not in SUFFIXES:
            continue
        rel = p.relative_to(root)
        if any(part.startswith(".") for part in rel.parts):
            continue
        try:
            text = p.read_text(encoding="utf-8-sig")
        except UnicodeDecodeError as e:
            raise InputError(f"{rel.as_posix()}: not UTF-8 ({e.reason})") from None
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        doc_id = rel.with_suffix("").as_posix()
        docs.append(Doc(doc_id, title_of(doc_id, text), text))
    if not docs:
        raise InputError(f"no .md or .txt documents under {root}")
    ids = [d.id for d in docs]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise InputError(f"two files map to the same doc id: {', '.join(dupes)}")
    return docs


def _strings(value: object, where: str, key: str) -> tuple[str, ...]:
    if value is None:
        return ()
    if isinstance(value, str):
        value = [value]
    if not isinstance(value, list) or not all(isinstance(v, str) and v for v in value):
        raise InputError(f"{where}: {key} must be a string or a list of strings")
    return tuple(value)


def parse_question(obj: object, where: str, n: int) -> Question:
    if not isinstance(obj, dict):
        raise InputError(f"{where}: each line must be a JSON object")
    q = obj.get("question")
    if not isinstance(q, str) or not q.strip():
        raise InputError(f"{where}: missing \"question\"")
    docs = _strings(obj.get("expected_docs", obj.get("expected_doc")), where, "expected_docs")
    docs = tuple(d.removesuffix(".md").removesuffix(".txt") for d in docs)
    answer = obj.get("answer", obj.get("expected_answer"))
    if answer is not None and (not isinstance(answer, str) or not answer.strip()):
        raise InputError(f"{where}: answer must be a non-empty string")
    if not docs and answer is None:
        raise InputError(f"{where}: give expected_docs, answer, or both")
    qid = obj.get("id", f"q{n:03d}")
    if not isinstance(qid, (str, int)):
        raise InputError(f"{where}: id must be a string or number")
    return Question(str(qid), q.strip(), docs, answer, _strings(obj.get("tags"), where, "tags"))


def load_questions(path: str | Path) -> list[Question]:
    p = Path(path)
    if not p.is_file():
        raise InputError(f"questions file not found: {p}")
    out = []
    for n, line in enumerate(p.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip() or line.lstrip().startswith("//"):
            continue
        where = f"{p.name}:{n}"
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as e:
            raise InputError(f"{where}: not JSON ({e.msg})") from None
        out.append(parse_question(obj, where, len(out) + 1))
    if not out:
        raise InputError(f"no questions in {p.name}")
    ids = [q.id for q in out]
    dupes = sorted({i for i in ids if ids.count(i) > 1})
    if dupes:
        raise InputError(f"duplicate question ids: {', '.join(dupes[:5])}")
    return out


def relevant_docs(q: Question, docs: list[Doc]) -> tuple[str, ...]:
    """Expected docs if named, else every doc whose text holds the answer span."""
    if q.expected_docs:
        return q.expected_docs
    assert q.answer is not None
    return tuple(d.id for d in docs if contains_span(d.text, q.answer))


def check(docs: list[Doc], questions: list[Question]) -> list[str]:
    """Problems worth a warning: unknown doc ids, spans that occur nowhere they should."""
    known = {d.id: d for d in docs}
    warnings = []
    for q in questions:
        missing = [d for d in q.expected_docs if d not in known]
        if missing:
            raise InputError(f"question {q.id}: unknown doc id {missing[0]!r}")
        if q.answer is not None:
            pool = [known[d] for d in q.expected_docs] or docs
            if not any(contains_span(d.text, q.answer) for d in pool):
                warnings.append(f"question {q.id}: answer span not found in "
                                f"{'its expected docs' if q.expected_docs else 'any doc'}")
        if not relevant_docs(q, docs):
            warnings.append(f"question {q.id}: no relevant doc, it can never be a hit")
    return warnings


def load(docs_dir: str | Path, questions_file: str | Path) -> Corpus:
    docs = load_docs(docs_dir)
    questions = load_questions(questions_file)
    return Corpus(docs, questions, check(docs, questions))
