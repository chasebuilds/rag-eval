"""The command line: commands, formats, exit codes."""

import json

import pytest

from rag_eval import cli, embed


@pytest.fixture
def args(demo_dir):
    return [str(demo_dir / "docs"), str(demo_dir / "questions.jsonl"), "--config",
            str(demo_dir / "rag-eval.toml"), "--bootstrap", "50"]


def test_compare_text(args, capsys):
    assert cli.main(["compare", *args]) == 0
    out = capsys.readouterr().out
    assert "Best at k=5 by answered" in out and "Vocabulary mismatch (10)" in out


def test_compare_writes_all_formats(args, tmp_path, capsys):
    out = tmp_path / "r"
    assert cli.main(["compare", *args, "--out", str(out), "--title", "T<x>"]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == ["leaderboard.csv", "questions.csv", "report.html", "report.json",
                     "report.txt"]
    assert "<title>T&lt;x&gt;</title>" in (out / "report.html").read_text(encoding="utf-8")
    assert "wrote" in capsys.readouterr().out


@pytest.mark.parametrize("fmt,first", [("json", "{"), ("csv", "rank,config"),
                                       ("html", "<!doctype html>"), ("text", "rag-eval")])
def test_stdout_formats(args, capsys, fmt, first):
    assert cli.main(["compare", *args, "--format", fmt]) == 0
    assert capsys.readouterr().out.startswith(first)


def test_format_subset_to_dir(args, tmp_path):
    out = tmp_path / "r"
    assert cli.main(["compare", *args, "--out", str(out), "--format", "json,csv",
                     "--quiet"]) == 0
    assert sorted(p.name for p in out.iterdir()) == ["leaderboard.csv", "questions.csv",
                                                     "report.json"]


def test_eval_single_config(args, capsys):
    assert cli.main(["eval", *args, "--chunker", "sentence", "--retriever", "tfidf",
                     "--format", "json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert [c["id"] for c in rep["configs"]] == ["sentence-3/2 + tfidf"]


def test_eval_defaults_to_paragraph_bm25(args, capsys):
    assert cli.main(["eval", *args, "--format", "json"]) == 0
    assert json.loads(capsys.readouterr().out)["configs"][0]["id"] == "paragraph + bm25"


def test_eval_rejects_two_configs(args, capsys):
    assert cli.main(["eval", *args, "--chunker", "fixed", "--chunker", "paragraph"]) == 2
    assert "one config" in capsys.readouterr().err


def test_narrowing_and_overrides(args, capsys):
    assert cli.main(["compare", *args, "--retriever", "bm25", "--k", "3", "--rank-by", "mrr",
                     "--seed", "1", "--format", "json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert len(rep["configs"]) == 3 and rep["settings"]["k"] == [3]
    assert rep["settings"]["rank_by"] == "mrr" and rep["settings"]["seed"] == 1


@pytest.mark.parametrize("spec,code", [("answered=0.5", 0), ("answered=0.99", 1),
                                       ("recall=0.95", 1), ("hit=0.1", 0)])
def test_fail_under(args, capsys, spec, code):
    assert cli.main(["compare", *args, "--fail-under", spec, "--quiet"]) == code
    err = capsys.readouterr().err
    assert ("is below" in err) == (code == 1)


@pytest.mark.parametrize("bad", [["--fail-under", "answered"], ["--fail-under", "x=0.5"],
                                 ["--fail-under", "hit=2"], ["--format", "pdf"],
                                 ["--k", "0"], ["--k", "x"], ["--rank-by", "f1"]])
def test_bad_arguments_exit_2(args, bad):
    with pytest.raises(SystemExit) as e:
        cli.main(["compare", *args, *bad])
    assert e.value.code == 2


def test_negative_bootstrap(args, capsys):
    assert cli.main(["compare", *args, "--bootstrap", "-1"]) == 2


def test_input_errors_exit_2(tmp_path, capsys):
    assert cli.main(["compare", str(tmp_path / "nope"), str(tmp_path / "q.jsonl")]) == 2
    assert "docs folder not found" in capsys.readouterr().err


def test_unknown_chunker_name(args, capsys):
    assert cli.main(["compare", *args, "--chunker", "semantic"]) == 2
    assert "no chunker named 'semantic'" in capsys.readouterr().err


def test_embed_url_adds_retrievers_and_uses_the_client(args, capsys, monkeypatch):
    calls = []

    def fake_post(url, body, headers, timeout):
        payload = json.loads(body)
        calls.append(url)
        vecs = [{"index": i, "embedding": [float(len(t) % 7), 1.0, float("steam" in t)]}
                for i, t in enumerate(payload["input"])]
        return json.dumps({"data": vecs}).encode()

    monkeypatch.setattr(embed, "urllib_post", fake_post)
    monkeypatch.setattr(embed.urllib.request, "urlopen", None)
    assert cli.main(["compare", *args, "--chunker", "paragraph", "--embed-url",
                     "http://localhost:11434", "--embed-model", "e", "--format", "json"]) == 0
    rep = json.loads(capsys.readouterr().out)
    assert [r["label"] for r in rep["retrievers"]] == ["bm25", "tfidf", "hybrid", "embed",
                                                       "hybrid-embed"]
    assert calls and all(u == "http://localhost:11434/v1/embeddings" for u in calls)


def test_no_network_without_embed_url(args, capsys, monkeypatch):
    def boom(*a, **k):
        raise AssertionError("network used")

    monkeypatch.setattr(embed, "urllib_post", boom)
    monkeypatch.setattr(embed.urllib.request, "urlopen", boom)
    assert cli.main(["compare", *args, "--quiet"]) == 0


def test_chunks_command(demo_dir, capsys):
    assert cli.main(["chunks", str(demo_dir / "docs"), "--chunker", "sentence",
                     "--doc", "manual/backflush"]) == 0
    out = capsys.readouterr().out
    assert out.startswith("sentence-3/2: ") and "--- manual/backflush#0 [" in out


def test_chunks_unknown_doc(demo_dir, capsys):
    assert cli.main(["chunks", str(demo_dir / "docs"), "--doc", "nope"]) == 2


def test_demo_command(tmp_path, capsys):
    assert cli.main(["demo", str(tmp_path / "d")]) == 0
    out = capsys.readouterr().out
    assert "wrote 62 docs and 150 questions (26 planted to fail)" in out
    assert (tmp_path / "d" / "questions.jsonl").exists()
    assert cli.main(["demo", str(tmp_path / "d")]) == 0


def test_demo_with_report(tmp_path, capsys):
    assert cli.main(["demo", str(tmp_path / "d"), "--report"]) == 0
    assert (tmp_path / "d" / "report" / "report.html").exists()


def test_demo_refuses_a_folder_with_other_docs(tmp_path, capsys):
    (tmp_path / "d" / "docs").mkdir(parents=True)
    (tmp_path / "d" / "docs" / "mine.md").write_text("keep me", encoding="utf-8")
    assert cli.main(["demo", str(tmp_path / "d")]) == 2
    assert (tmp_path / "d" / "docs" / "mine.md").read_text(encoding="utf-8") == "keep me"


def test_version(capsys):
    with pytest.raises(SystemExit):
        cli.main(["--version"])
    assert capsys.readouterr().out.strip() == "rag-eval 0.1.0"


def test_module_entry_point():
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "rag_eval", "--version"], capture_output=True,
                       text=True, check=False)
    assert r.returncode == 0 and "rag-eval" in r.stdout
