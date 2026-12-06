"""Text, JSON and CSV renderings of a report. The HTML page lives in html_report.py.

Every writer is a pure function of the report, so the same report gives the same bytes.
"""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from .evaluate import CAUSE_TEXT, CAUSES
from .metrics import METRICS

NAMES = {"recall": "recall", "precision": "precision", "mrr": "MRR", "ndcg": "nDCG",
         "hit": "hit rate", "span": "span coverage", "answered": "answered"}


def pct(x: float) -> str:
    return f"{x * 100:.1f}%"


def dump_json(report: dict[str, Any]) -> str:
    return json.dumps(report, ensure_ascii=False, separators=(",", ":")) + "\n"


def headline(report: dict[str, Any]) -> dict[str, Any]:
    """The numbers a reader wants first: best and worst config, the gap, the misses."""
    s = report["settings"]
    k, metric = str(s["primary_k"]), s["rank_by"]
    rk = report["ranking"]
    best, worst = rk[0], rk[-1]
    groups = report["failures"]["groups"]
    return {
        "k": s["primary_k"], "metric": metric, "best": best["config"],
        "best_value": best["value"], "best_lo": best["lo"], "best_hi": best["hi"],
        "worst": worst["config"], "worst_value": worst["value"],
        "tied": sum(1 for r in rk if r["tied"]),
        "configs": len(rk), "questions": report["input"]["questions"],
        "misses": len(report["failures"]["every_config_misses"]),
        "groups": {c: len(groups[c]) for c in CAUSES if groups[c]},
        "best_metrics": next(c for c in report["configs"]
                             if c["id"] == best["config"])["metrics"][k],
    }


def table(rows: list[list[str]], right: set[int]) -> list[str]:
    widths = [max(len(r[i]) for r in rows) for i in range(len(rows[0]))]
    out = []
    for n, r in enumerate(rows):
        cells = [c.rjust(widths[i]) if i in right else c.ljust(widths[i])
                 for i, c in enumerate(r)]
        out.append("  ".join(cells).rstrip())
        if n == 0:
            out.append("  ".join("-" * w for w in widths))
    return out


def text(report: dict[str, Any], limit: int = 12) -> str:
    s, inp = report["settings"], report["input"]
    h = headline(report)
    k = str(s["primary_k"])
    metric = s["rank_by"]
    ci = f"{s['ci_level'] * 100:g}%"
    lines = [
        f"rag-eval {report['tool']['version']}: {inp['docs']} docs, {inp['questions']} "
        f"questions, {len(report['chunkers'])} chunkers x {len(report['retrievers'])} "
        f"retrievers",
        "",
        f"Best at k={k} by {NAMES[metric]}: {h['best']}  {pct(h['best_value'])} "
        f"({ci} CI {pct(h['best_lo'])} to {pct(h['best_hi'])})",
    ]
    if h["configs"] > 1:
        lines.append(f"Statistically tied with the best: {h['tied'] - 1} of "
                     f"{h['configs'] - 1} other configs (paired bootstrap, "
                     f"{s['bootstrap']} resamples)")
    lines.append("")
    head = ["#", "config"] + [NAMES[m] for m in ("answered", "recall", "mrr", "ndcg", "span")]
    head += [f"vs best ({NAMES[metric]})"]
    rows = [head]
    by_id = {c["id"]: c for c in report["configs"]}
    for r in report["ranking"]:
        m = by_id[r["config"]]["metrics"][k]
        delta = "best" if r["rank"] == 1 else (
            f"{r['delta'] * 100:+.1f} [{r['delta_lo'] * 100:+.1f}, {r['delta_hi'] * 100:+.1f}]"
            + (" tie" if r["tied"] else ""))
        rows.append([str(r["rank"]), r["config"]] +
                    [pct(m[x]["mean"]) for x in ("answered", "recall", "mrr", "ndcg", "span")]
                    + [delta])
    lines += table(rows, {0, 2, 3, 4, 5, 6})
    lines += ["", f"Metrics at k={k}; deltas in points with {ci} intervals."]
    lines += ["", "Chunkers:"]
    for c in report["chunkers"]:
        lines.append(f"  {c['label']:<18} {c['chunks']:>5} chunks, {c['mean_words']:.0f} words "
                     f"on average, {c['split_spans']} answer spans cut by a boundary")
    misses = report["failures"]["every_config_misses"]
    qs = {q["id"]: q for q in report["questions"]}
    lines += ["", f"Questions every config misses at k={k}: {len(misses)} of "
                  f"{inp['questions']}"]
    for cause in CAUSES:
        ids = report["failures"]["groups"][cause]
        if not ids:
            continue
        lines.append(f"  {CAUSE_TEXT[cause]} ({len(ids)})")
        for qid in ids[:limit]:
            q = qs[qid]
            extra = ""
            row = next(m for m in misses if m["id"] == qid)
            if row.get("distractor"):
                extra = f"  [outranked by {row['distractor']}]"
            lines.append(f"    {qid}  {q['question']}{extra}")
        if len(ids) > limit:
            lines.append(f"    ... and {len(ids) - limit} more")
    if report["warnings"]:
        lines += ["", "Warnings:"] + [f"  {w}" for w in report["warnings"]]
    return "\n".join(lines) + "\n"


def leaderboard_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    head = ["rank", "config", "chunker", "retriever", "k"]
    for m in METRICS:
        head += [m, f"{m}_lo", f"{m}_hi"]
    w.writerow(head)
    rank = {r["config"]: r["rank"] for r in report["ranking"]}
    for c in sorted(report["configs"], key=lambda c: rank[c["id"]]):
        for k in report["settings"]["k"]:
            m = c["metrics"][str(k)]
            row: list[object] = [rank[c["id"]], c["id"], c["chunker"], c["retriever"], k]
            for name in METRICS:
                row += [f"{m[name][x]:.4f}" for x in ("mean", "lo", "hi")]
            w.writerow(row)
    return buf.getvalue()


def questions_csv(report: dict[str, Any]) -> str:
    buf = io.StringIO()
    w = csv.writer(buf, lineterminator="\n")
    k = str(report["settings"]["primary_k"])
    ids = [c["id"] for c in report["configs"]]
    w.writerow(["id", "question", "tags", "relevant", "answer", "term_overlap", "answered_by",
                "every_config_misses", *ids])
    cause = {m["id"]: m["cause"] for m in report["failures"]["every_config_misses"]}
    for q in report["questions"]:
        cells = []
        for cid in ids:
            r = q["results"][cid]
            cells.append("answered" if r["m"][k]["answered"] else r.get("cause", "miss"))
        w.writerow([q["id"], q["question"], " ".join(q["tags"]), " ".join(q["relevant"]),
                    q["answer"] or "", f"{q['overlap']:.3f}", q["answered_by"],
                    cause.get(q["id"], ""), *cells])
    return buf.getvalue()
