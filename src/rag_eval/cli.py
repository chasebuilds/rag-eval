"""Command line: rag-eval compare | eval | chunks | demo.

Exit codes: 0 done, 1 below a --fail-under threshold, 2 bad arguments or input.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from . import __version__, chunking, config, html_report, outputs, synth
from .corpus import InputError, load, load_docs
from .embed import EmbeddingClient
from .evaluate import evaluate
from .metrics import METRICS
from .text import count_words

FORMATS = ("text", "json", "csv", "html")


def formats(value: str) -> list[str]:
    parts = [p.strip() for p in value.split(",") if p.strip()]
    if parts == ["all"]:
        return list(FORMATS)
    bad = [p for p in parts if p not in FORMATS]
    if bad or not parts:
        raise argparse.ArgumentTypeError(f"formats are {', '.join(FORMATS)} or all")
    return parts


def threshold(value: str) -> tuple[str, float]:
    name, sep, num = value.partition("=")
    try:
        x = float(num)
    except ValueError:
        x = -1.0
    if not sep or name not in METRICS or not 0 <= x <= 1:
        raise argparse.ArgumentTypeError("use METRIC=VALUE, for example answered=0.8")
    return name, x


def positive(value: str) -> int:
    try:
        n = int(value)
    except ValueError:
        n = 0
    if n < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return n


def add_eval_args(p: argparse.ArgumentParser, single: bool) -> None:
    p.add_argument("docs", help="folder of .md and .txt documents")
    p.add_argument("questions", help="JSONL file of questions")
    p.add_argument("--config", metavar="FILE", help="TOML config with the grid")
    p.add_argument("--chunker", action="append", metavar="NAME",
                   help="fixed, paragraph, sentence or a config label (repeatable)")
    p.add_argument("--retriever", action="append", metavar="NAME",
                   help="bm25, tfidf, hybrid, embed or a config label (repeatable)")
    p.add_argument("--k", action="append", type=positive, metavar="N",
                   help="cutoff to report (repeatable)")
    p.add_argument("--rank-by", choices=METRICS, help="metric that orders configs")
    p.add_argument("--bootstrap", type=int, metavar="N", help="resamples for the intervals")
    p.add_argument("--seed", type=int, metavar="N", help="bootstrap seed")
    p.add_argument("--embed-url", metavar="URL",
                   help="OpenAI-compatible base URL; adds the embedding retrievers")
    p.add_argument("--embed-model", metavar="NAME", help="embedding model name")
    p.add_argument("--format", type=formats, default=None, metavar="LIST",
                   help="text,json,csv,html or all (default: text, plus all with --out)")
    p.add_argument("--out", metavar="DIR", help="write report files here")
    p.add_argument("--title", default=None, help="HTML page title")
    p.add_argument("--fail-under", type=threshold, action="append", metavar="METRIC=X",
                   help="exit 1 if the top config is below X at the primary k")
    p.add_argument("--quiet", action="store_true", help="no text on stdout")
    p.set_defaults(single=single)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="rag-eval", description="Evaluate retrieval for RAG on your own documents.")
    ap.add_argument("--version", action="version", version=f"rag-eval {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("compare", help="run the chunker x retriever x k grid")
    add_eval_args(c, single=False)
    e = sub.add_parser("eval", help="score one chunker and one retriever")
    add_eval_args(e, single=True)
    ch = sub.add_parser("chunks", help="show how a chunker cuts the documents")
    ch.add_argument("docs")
    ch.add_argument("--chunker", default="paragraph", metavar="NAME")
    ch.add_argument("--config", metavar="FILE")
    ch.add_argument("--doc", metavar="ID", help="print this document's chunks")
    d = sub.add_parser("demo", help="write the seeded synthetic corpus and questions")
    d.add_argument("out", nargs="?", default="rag-demo")
    d.add_argument("--seed", type=int, default=synth.SEED)
    d.add_argument("--report", action="store_true", help="also run compare into OUT/report")
    return ap


def grid(args: argparse.Namespace) -> config.Config:
    cfg = config.load(args.config)
    chunkers = args.chunker or (["paragraph"] if args.single and len(cfg.chunkers) > 1
                                else None)
    retrievers = args.retriever or (["bm25"] if args.single and len(cfg.retrievers) > 1
                                    else None)
    if args.embed_url:
        cfg = config.with_embedding(cfg)
    else:
        cfg = config.without_embedding(cfg)
    cfg = config.subset(cfg, chunkers, retrievers, args.k)
    if args.single and (len(cfg.chunkers) != 1 or len(cfg.retrievers) != 1):
        raise InputError("eval scores one config; use compare for several")
    changes: dict[str, Any] = {}
    if args.rank_by:
        changes["rank_by"] = args.rank_by
    if args.bootstrap is not None:
        if args.bootstrap < 0:
            raise InputError("--bootstrap must be at least 0")
        changes["bootstrap"] = args.bootstrap
    if args.seed is not None:
        changes["seed"] = args.seed
    if args.embed_model:
        changes["embed_model"] = args.embed_model
    if changes:
        cfg = config.validate(replace(cfg, **changes))
    return cfg


def write_outputs(report: dict[str, Any], texts: dict[str, str], out: Path, fmts: list[str],
                  title: str | None) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files: dict[Path, str] = {}
    if "text" in fmts:
        files[out / "report.txt"] = outputs.text(report)
    if "json" in fmts:
        files[out / "report.json"] = outputs.dump_json(report)
    if "csv" in fmts:
        files[out / "leaderboard.csv"] = outputs.leaderboard_csv(report)
        files[out / "questions.csv"] = outputs.questions_csv(report)
    if "html" in fmts:
        files[out / "report.html"] = html_report.render(report, texts,
                                                        title or "rag-eval report")
    for p, body in files.items():
        p.write_bytes(body.encode("utf-8"))
    return list(files)


def run_eval(args: argparse.Namespace) -> int:
    cfg = grid(args)
    corpus = load(args.docs, args.questions)
    embedder = None
    if args.embed_url:
        embedder = EmbeddingClient(args.embed_url, model=cfg.embed_model,
                                   batch=cfg.embed_batch)
    report = evaluate(corpus, cfg, embedder,
                      (Path(args.docs).name or "docs", Path(args.questions).name))
    texts = {d.id: d.text for d in corpus.docs}
    fmts = args.format or (list(FORMATS) if args.out else ["text"])
    if args.out:
        written = write_outputs(report, texts, Path(args.out), fmts, args.title)
        if not args.quiet:
            print(outputs.text(report), end="")
            print(f"\nwrote {', '.join(p.name for p in written)} to {args.out}")
    elif not args.quiet:
        if fmts == ["json"]:
            print(outputs.dump_json(report), end="")
        elif fmts == ["csv"]:
            print(outputs.leaderboard_csv(report), end="")
        elif fmts == ["html"]:
            print(html_report.render(report, texts, args.title or "rag-eval report"), end="")
        else:
            print(outputs.text(report), end="")
    failed = []
    top = report["ranking"][0]["config"]
    metrics = next(c for c in report["configs"] if c["id"] == top)["metrics"]
    k = str(report["settings"]["primary_k"])
    for name, x in args.fail_under or []:
        got = metrics[k][name]["mean"]
        if got < x:
            failed.append(f"{name}@{k} = {got:.3f} is below {x}")
    for f in failed:
        print(f"rag-eval: {top}: {f}", file=sys.stderr)
    return 1 if failed else 0


def run_chunks(args: argparse.Namespace) -> int:
    cfg = config.subset(config.load(args.config), [args.chunker], None, None)
    spec = cfg.chunkers[0]
    docs = load_docs(args.docs)
    chunks = chunking.chunk(spec, docs)
    words = sorted(count_words(c.text) for c in chunks)
    print(f"{spec.label}: {len(chunks)} chunks over {len(docs)} docs, words per chunk "
          f"min {words[0]}, median {words[len(words) // 2]}, max {words[-1]}")
    if args.doc:
        ids = {d.id: i for i, d in enumerate(docs)}
        if args.doc not in ids:
            raise InputError(f"no doc with id {args.doc!r}")
        for c in chunks:
            if c.doc == ids[args.doc]:
                print(f"\n--- {c.id} [{c.start}:{c.end}]")
                print(c.text)
    return 0


def run_demo(args: argparse.Namespace) -> int:
    out = Path(args.out)
    b = synth.generate(out, seed=args.seed)
    n = sum(len(v) for v in b.planted.values())
    print(f"wrote {len(b.docs)} docs and {len(b.questions)} questions ({n} planted to fail) "
          f"to {out}")
    if args.report:
        ns = build_parser().parse_args(["compare", str(out / "docs"),
                                        str(out / "questions.jsonl"), "--config",
                                        str(out / "rag-eval.toml"), "--out",
                                        str(out / "report"), "--quiet"])
        run_eval(ns)
        print(f"report: {out / 'report' / 'report.html'}")
    else:
        print(f"next: rag-eval compare {out / 'docs'} {out / 'questions.jsonl'} "
              f"--config {out / 'rag-eval.toml'} --out {out / 'report'}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        if args.cmd in ("compare", "eval"):
            return run_eval(args)
        if args.cmd == "chunks":
            return run_chunks(args)
        return run_demo(args)
    except InputError as e:
        print(f"rag-eval: {e}", file=sys.stderr)
        return 2
