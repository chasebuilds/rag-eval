"""Small in-memory corpora for unit tests."""

from __future__ import annotations

from rag_eval.config import Config
from rag_eval.corpus import Corpus, Doc, Question, check
from rag_eval.evaluate import evaluate


def doc(doc_id: str, text: str) -> Doc:
    return Doc(doc_id, doc_id, text)


def q(qid: str, question: str, docs: tuple[str, ...] = (), answer: str | None = None,
      tags: tuple[str, ...] = ()) -> Question:
    return Question(qid, question, docs, answer, tags)


def corpus(docs: list[Doc], questions: list[Question]) -> Corpus:
    return Corpus(docs, questions, check(docs, questions))


def run(docs: list[Doc], questions: list[Question], **cfg) -> dict:
    cfg.setdefault("bootstrap", 50)
    return evaluate(corpus(docs, questions), Config(**cfg))
