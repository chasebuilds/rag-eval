"""The single-file HTML report: self-contained, escaped, and in step with the Python rules."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
from helpers import doc, q, run

from rag_eval import html_report
from rag_eval.chunking import ChunkerSpec
from rag_eval.retrieval import RetrieverSpec
from rag_eval.text import STOPWORDS, terms

ROOT = Path(__file__).resolve().parents[1]
JS = (ROOT / "src/rag_eval/assets/report.js").read_text(encoding="utf-8")
CSS = (ROOT / "src/rag_eval/assets/report.css").read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def page(demo_report, demo_texts):
    return html_report.render(demo_report, demo_texts)


def data_of(html):
    m = re.search(r'<script type="application/json" id="data">(.*?)</script>', html, re.S)
    return json.loads(m.group(1))


def test_page_is_self_contained(page):
    assert page.startswith("<!doctype html>")
    assert not re.search(r'(src|href)="(https?:)?//', page)
    assert "@import" not in page and "url(http" not in page
    urls = re.findall(r"https?://[^\s\"')]+", page)
    assert urls and all(u.startswith("http://www.w3.org/2000/svg") for u in urls)


def test_placeholders_filled(page):
    assert "{{" not in page


def test_data_round_trips(page, demo_report):
    d = data_of(page)
    assert d["headline"]["best"] == demo_report["ranking"][0]["config"]
    assert len(d["questions"]) == 150 and len(d["docs"]) == 62
    q0 = d["questions"][0]
    assert set(q0) == {"id", "question", "relevant", "answer", "tags", "overlap",
                       "answered_by", "res"}
    res = next(iter(q0["res"].values()))
    assert set(res) <= {"r", "a", "h", "c", "d"} and len(res["a"]) == 4


def test_page_ranges_point_into_docs(page):
    d = data_of(page)
    for ch in d["chunkers"]:
        for di, a, b in ch["ranges"][:50]:
            text = d["docs"][di]["text"]
            assert 0 <= a < b <= len(text) and text[a:b].strip() == text[a:b]


def test_hostile_text_is_escaped():
    evil = "</script><script>alert(1)</script> &   <b>"
    docs = [doc("a", f"# T\n\n{evil} descale"), doc("b", "other")]
    rep = run(docs, [q("x", f"{evil} descale", ("a",))],
              chunkers=(ChunkerSpec("paragraph"),), retrievers=(RetrieverSpec("bm25"),))
    html = html_report.render(rep, {"a": docs[0].text, "b": docs[1].text}, title="<t>")
    body = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert "<" not in body and ">" not in body and " " not in body
    assert "<title>&lt;t&gt;</title>" in html
    assert data_of(html)["questions"][0]["question"].startswith("</script>")


def test_description_default(demo_report, demo_texts, page):
    assert 'answers 82.7% of 150 questions at k=5; 26 are missed by every config.' in page


def test_js_stopwords_match_python():
    m = re.search(r"const STOP = new Set\(\('([a-z ]+)'\)\.split", JS)
    assert set(m.group(1).split()) == set(STOPWORDS)


def test_js_has_every_view_and_ready_flag():
    for v in ("overview", "leaderboard", "grid", "failures", "questions", "method"):
        assert f"views.{v} = " in JS
    assert "dataset.ready = '1'" in JS


def test_css_has_both_themes():
    assert "@media (prefers-color-scheme: dark)" in CSS and ':root[data-theme="dark"]' in CSS
    assert ':root:not([data-theme="light"])' in CSS


def test_cause_colours_defined_for_every_cause():
    from rag_eval.evaluate import CAUSES

    for c in CAUSES:
        assert f"--cause-{c}:" in CSS


NODE = shutil.which("node")
SAMPLES = ["How often should I descale the V2?", "Filters, TABLETS and glass!", "E09: it's 9.5 bar",
           "the of and", "Is the gasket worn? Yes, it is.", "café latte art"]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_js_terms_match_python():
    start = JS.index("const STOP")
    end = JS.index("function spanRange")
    script = (JS[start:end] + "\nprocess.stdout.write(JSON.stringify("
              + json.dumps(SAMPLES) + ".map(terms)));")
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == [terms(s) for s in SAMPLES]


@pytest.mark.skipif(NODE is None, reason="node not installed")
def test_js_highlight_marks_terms_span_and_boundaries():
    start = JS.index("const STOP")
    end = JS.index("/* ---- tooltip")
    esc = ("const esc = (s) => String(s ?? '').replace(/[&<>\"']/g, (c) => ({ '&': '&amp;', "
           "'<': '&lt;', '>': '&gt;', '\"': '&quot;', \"'\": '&#39;' }[c]));\n")
    script = esc + JS[start:end] + (
        "\nconst t = 'Drop one cleaning tablet into it. <b> Lock it.';"
        "\nprocess.stdout.write(highlight(t, terms('cleaning tablets lock'), "
        "'one cleaning  tablet into', [[9, '>1', true]]));")
    out = subprocess.run([NODE, "-e", script], capture_output=True, text=True,
                         check=True).stdout
    assert out == ('Drop <mark class="a">one </mark><span class="cb cut">&gt;1</span>'
                   '<mark class="a"><mark class="q">cleaning</mark> <mark class="q">tablet'
                   '</mark> into</mark> it. &lt;b&gt; <mark class="q">Lock</mark> it.')


def test_escape_in_search_clears_the_filter():
    js = (ROOT / "src" / "rag_eval" / "assets" / "report.js").read_text(encoding="utf-8")
    i = js.index("e.key === 'Escape' && !open && document.activeElement === $('#q')")
    body = js[i:i + 300]
    for needle in ("q.value = ''", "dispatchEvent(new Event('input'))", "q.blur()"):
        assert needle in body


def test_number_keys_switch_dock_views():
    js = (ROOT / "src" / "rag_eval" / "assets" / "report.js").read_text(encoding="utf-8")
    i = js.index("/^[1-9]$/.test(e.key)")
    body = js[i - 200:i + 200]
    needles = ("!open", "!typing", "!e.ctrlKey", "$$('.dock button')[Number(e.key) - 1]",
               "location.hash = b.dataset.view")
    for needle in needles:
        assert needle in body
