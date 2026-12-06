"""Build the committed demo: examples/demo/** and the GitHub Pages report docs/index.html.

`python tools/make_examples.py` calls build(); the tests build into a temp folder and compare
every file byte for byte with the committed copies.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from . import config, html_report, outputs, synth
from .corpus import load
from .evaluate import evaluate

SITE = "https://chasebuilds.github.io/rag-eval/"
TITLE = "rag-eval demo: which retrieval setup answers the questions"
DESCRIPTION = ("rag-eval on a seeded synthetic corpus: 62 pages of docs for an invented "
               "espresso machine, 150 questions, 3 chunkers x 3 retrievers, and the "
               "questions every config misses, grouped by why.")


def social_head() -> str:
    tags = [
        ('property="og:type"', "website"),
        ('property="og:title"', TITLE),
        ('property="og:description"', DESCRIPTION),
        ('property="og:url"', SITE),
        ('property="og:image"', SITE + "media/og.png"),
        ('property="og:image:width"', "1200"),
        ('property="og:image:height"', "630"),
        ('name="twitter:card"', "summary_large_image"),
        ('name="twitter:title"', TITLE),
        ('name="twitter:description"', DESCRIPTION),
        ('name="twitter:image"', SITE + "media/og.png"),
    ]
    lines = [f'<meta {attr} content="{value}">' for attr, value in tags]
    lines.append(f'<link rel="canonical" href="{SITE}">')
    lines.append('<link rel="icon" type="image/svg+xml" href="favicon.svg">')
    return "\n".join(lines) + "\n"


def run(demo: Path) -> tuple[dict[str, Any], dict[str, str]]:
    cfg = config.load(demo / "rag-eval.toml")
    corpus = load(demo / "docs", demo / "questions.jsonl")
    report = evaluate(corpus, cfg, None, ("docs", "questions.jsonl"))
    return report, {d.id: d.text for d in corpus.docs}


def build(root: str | Path) -> dict[str, Any]:
    """Regenerate examples/demo (inputs and out/) and docs/index.html under root."""
    root = Path(root)
    demo = root / "examples" / "demo"
    shutil.rmtree(demo / "docs", ignore_errors=True)
    synth.generate(demo)
    report, texts = run(demo)
    out = demo / "out"
    out.mkdir(parents=True, exist_ok=True)
    files = {
        out / "report.txt": outputs.text(report),
        out / "leaderboard.csv": outputs.leaderboard_csv(report),
        out / "questions.csv": outputs.questions_csv(report),
        root / "docs" / "index.html": html_report.render(report, texts, TITLE, social_head(),
                                                         DESCRIPTION),
    }
    for path, body in files.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(body.encode("utf-8"))
    return report
