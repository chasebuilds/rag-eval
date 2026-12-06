"""The single-file HTML report: template, CSS, JS and the report data inlined.

No network requests: no fonts, scripts or images are fetched. The data sits in a
<script type="application/json"> block with "<", ">", "&" and U+2028/U+2029 escaped, so a
document or question cannot close the script element or inject markup. Documents ship once,
as text; chunks are (doc, start, end) ranges into them, so the page can show any chunk of any
config with its boundaries, query-term highlights and the answer span marked.
"""

from __future__ import annotations

import json
from html import escape
from importlib.resources import files
from typing import Any

from .outputs import headline

ASSETS = files("rag_eval") / "assets"


def _asset(name: str) -> str:
    return (ASSETS / name).read_text(encoding="utf-8")


def embed_json(data: object) -> str:
    text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    return (text.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def page_data(report: dict[str, Any], texts: dict[str, str]) -> dict[str, Any]:
    """The report reshaped for the page: per-question results cut to what it draws."""
    ks = [str(k) for k in report["settings"]["k"]]
    questions = []
    for q in report["questions"]:
        res = {}
        for cid, r in q["results"].items():
            row: dict[str, Any] = {
                "r": r["ranked"],
                "a": [int(bool(r["m"][k]["answered"])) for k in ks],
                "h": [int(bool(r["m"][k]["hit"])) for k in ks],
            }
            if "cause" in r:
                row["c"] = r["cause"]
            if "distractor" in r:
                row["d"] = r["distractor"]
            res[cid] = row
        questions.append({k: q[k] for k in ("id", "question", "relevant", "answer", "tags",
                                             "overlap", "answered_by")} | {"res": res})
    docs = [{"id": d["id"], "title": d["title"], "text": texts[d["id"]]}
            for d in report["docs"]]
    keep = ("tool", "settings", "input", "retrievers", "configs", "ranking", "failures",
            "warnings")
    return {k: report[k] for k in keep} | {
        "chunkers": report["chunkers"], "questions": questions, "docs": docs,
        "headline": headline(report)}


def render(report: dict[str, Any], texts: dict[str, str], title: str = "rag-eval report",
           head: str = "", description: str | None = None) -> str:
    h = headline(report)
    desc = description or (f"{h['best']} answers {h['best_value'] * 100:.1f}% of "
                           f"{h['questions']} questions at k={h['k']}; {h['misses']} are "
                           f"missed by every config.")
    page = _asset("report.html")
    page = page.replace("{{TITLE}}", escape(title)).replace("{{DESCRIPTION}}", escape(desc))
    page = page.replace("{{HEAD}}", head).replace("{{CSS}}", _asset("report.css"))
    page = page.replace("{{JS}}", _asset("report.js"))
    return page.replace("{{DATA}}", embed_json(page_data(report, texts)))
