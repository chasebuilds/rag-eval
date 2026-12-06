# rag-eval

[![CI](https://github.com/chasebuilds/rag-eval/actions/workflows/ci.yml/badge.svg)](https://github.com/chasebuilds/rag-eval/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Which chunker and retriever should your RAG pipeline use, and which questions will it still get wrong?
`rag-eval` runs every chunker x retriever pair over your own documents and questions, scores them
with confidence intervals, and sorts the questions that every config misses by why they fail.

Pure Python 3.11+, standard library only at runtime. Runs offline; the only network call is an
optional embeddings endpoint (a local Ollama, for example) that you name with `--embed-url`.

![The HTML report: leaderboard, failure browser and question sheet](docs/media/hero.gif)

Live demo report: https://chasebuilds.github.io/rag-eval/

## What it answers

On the bundled demo (62 synthetic espresso-machine docs, 150 questions, 3 chunkers x 3 retrievers):

- **Best config:** `fixed-80/20 + bm25` answers **82.7%** of questions at k=5 (95% CI 76.6% to 88.7%).
- **Tied with it:** `fixed-80/20 + hybrid` and `fixed-80/20 + tfidf` at 81.3% (paired difference
  -1.3 points, CI [-3.3, +0.0]).
- **Clearly worse:** every paragraph and sentence config, 72.7% to 73.3% (-9.3 to -10.0 points,
  intervals that exclude zero).
- **The retriever barely matters here; the chunker does.** Recall@5 is 86.7% to 89.3% for all nine
  configs, so every config finds the right page about as often. With the smaller paragraph and
  sentence chunks, the chunk that holds the answer more often ranks below k: 11 to 12 wrong-chunk
  misses per config, against none for `fixed-80/20`.
- **26 of 150 questions are missed by every config**, and the report names the cause of each:
  10 answers split across a chunk boundary, 10 vocabulary mismatches, 6 distractor pages that
  outrank the right one. Those are exactly the 26 failures the generator planted.

## Quickstart

```sh
git clone https://github.com/chasebuilds/rag-eval
cd rag-eval
python -m venv .venv
.venv/bin/pip install -e .            # Windows: .venv\Scripts\pip install -e .

rag-eval demo rag-demo                # write the synthetic corpus, questions and config
rag-eval compare rag-demo/docs rag-demo/questions.jsonl --config rag-demo/rag-eval.toml \
    --out rag-report                  # report.txt, report.json, two CSVs, report.html
```

Open `rag-report/report.html` in a browser. It is one file with no external requests.

Other commands:

```sh
rag-eval eval DOCS QUESTIONS --chunker sentence --retriever tfidf   # one config
rag-eval chunks DOCS --chunker paragraph --doc manual/backflush     # see the chunks
rag-eval demo rag-demo --report                                     # demo plus its report
```

## Inputs

**Docs:** a folder of `.md` and `.txt` files, read recursively. A doc's id is its path without the
suffix (`manual/backflush`). The first `# Heading` is its title.

**Questions:** JSONL, one object per line.

```json
{"id": "q001", "question": "Display shows E09, what do I do?", "expected_docs": ["support/error-codes"], "answer": "the reservoir is not seated", "tags": ["support", "rephrased"]}
```

| field | required | meaning |
| --- | --- | --- |
| `question` | yes | the query text |
| `expected_docs` (or `expected_doc`) | this, `answer`, or both | doc ids that count as relevant (a string or a list) |
| `answer` (or `expected_answer`) | this, `expected_docs`, or both | a span that must appear in a retrieved chunk |
| `id` | no | defaults to the line number (`q001`, `q002`, ...) |
| `tags` | no | grouped in the report |

**Config:** TOML, every key optional. Without one the grid is `fixed-120/20`, `paragraph` and
`sentence-3/2` x `bm25`, `tfidf` and `hybrid`. The demo's config is
[`examples/demo/rag-eval.toml`](examples/demo/rag-eval.toml):

```toml
[eval]
k = [1, 3, 5, 10]
primary_k = 5
rank_by = "answered"
bootstrap = 1000
seed = 7

[[chunker]]
kind = "fixed"
size = 80
overlap = 20

[[retriever]]
kind = "bm25"
k1 = 1.2
b = 0.75

[[retriever]]
kind = "hybrid"
of = ["bm25", "tfidf"]
rrf_k = 60
```

## Chunkers and retrievers

| kind | what it does | settings |
| --- | --- | --- |
| `fixed` | windows of `size` words, `overlap` words shared with the next | `size`, `overlap` |
| `paragraph` | blank-line blocks; a heading joins the block under it; long blocks split at `max_words` | `max_words` |
| `sentence` | `window` sentences per chunk, moving `stride` sentences each step | `window`, `stride` |
| `bm25` | Okapi BM25 with Lucene idf | `k1`, `b` |
| `tfidf` | cosine over (1 + ln tf) x idf vectors | none |
| `embed` | cosine over vectors from an OpenAI-compatible `/v1/embeddings` endpoint | needs `--embed-url` |
| `hybrid` | reciprocal rank fusion of the retrievers in `of` | `of`, `rrf_k` |

Every chunk is a character range into the original file, so span checks and highlights use the
real text.

## Definitions

Relevance is per document: a chunk is relevant when it comes from an expected doc. All metrics are
computed per question at each k and averaged, with a seeded bootstrap 95% interval.

| metric | meaning |
| --- | --- |
| recall@k | share of expected docs that appear in the top k chunks |
| precision@k | relevant chunks in the top k, divided by k |
| MRR | 1 / rank of the first relevant chunk (0 if none in the top k) |
| nDCG@k | discounted gain of relevant docs, first chunk per doc, over the ideal order |
| hit rate | 1 if any relevant chunk is in the top k |
| span coverage | 1 if one retrieved chunk contains the whole answer span (case and spacing folded) |
| answered | hit and span coverage both: the right doc and the whole answer in one chunk |
| vs best | paired bootstrap difference to the top config; "tie" when its interval includes 0 |

For a question that every config misses, each config gets a cause, and the majority wins:

| cause | test |
| --- | --- |
| split | the answer span is in the doc, but no chunk of this chunker contains all of it |
| wrong chunk | the right doc is retrieved, but not the chunk with the answer |
| vocabulary | the question shares at most 34% of its terms with the expected doc (`vocab_overlap_max`) |
| distractor | another doc that shares the question's terms ranks above the expected one |

## Screenshots

| | |
| --- | --- |
| ![Overview](docs/media/overview.png) | ![Leaderboard with intervals](docs/media/leaderboard.png) |
| Overview: best config, ties, misses by cause | Leaderboard: every config with its interval and paired difference |
| ![Failure browser](docs/media/failures.png) | ![Answer split across a chunk boundary](docs/media/split.png) |
| Failure browser: questions every config misses, grouped by cause | Question sheet: where the answer sits and where each chunk boundary cuts it |

## Outputs

`--format text,json,csv,html` or `all`. With `--out DIR` the default is all of them:

| file | contents |
| --- | --- |
| `report.txt` | leaderboard, chunker stats, the questions every config misses |
| `report.json` | everything: settings, per-config metrics and intervals, per-question rankings and causes |
| `leaderboard.csv` | one row per config, every metric at every k with its interval |
| `questions.csv` | one row per question x config |
| `report.html` | single file, inline SVG, light and dark, views for overview, leaderboard, grid, failures, questions and method |

## In CI

`--fail-under METRIC=X` exits 1 when the top config falls below X at the primary k. This repo's
own workflow runs the demo that way:

```yaml
- run: rag-eval demo demo
- run: rag-eval compare demo/docs demo/questions.jsonl --config demo/rag-eval.toml --out demo/report --fail-under answered=0.75
- run: cat demo/report/report.txt >> "$GITHUB_STEP_SUMMARY"
```

Exit codes: 0 ok, 1 below a `--fail-under` floor, 2 bad input.

## Optional embeddings

```sh
rag-eval compare DOCS QUESTIONS --embed-url http://localhost:11434 --embed-model nomic-embed-text
```

This adds `embed` and `hybrid-embed` (BM25 + embeddings by RRF) to the grid. Each chunk is embedded
once per chunker. Without `--embed-url` nothing touches the network; the tests mock the endpoint
and fail if the HTTP client is ever called.

## The demo corpus

**All data in this repo is synthetic.** `rag-eval demo` writes a made-up manual, support pages and
FAQ for a fictional espresso machine (the Verdella V2), plus outdated V1 pages, community posts and service
notes that act as distractors. A seeded generator (`src/rag_eval/synth.py`) plants three kinds of
failure:

- **vocabulary:** questions phrased with words the doc never uses ("H2O" and "jug" for a water tank)
- **split:** four-step procedures padded so that no demo chunker keeps all four steps together
- **distractor:** questions that match an old V1 page's wording better than the current page

`rag-eval demo examples/demo` regenerates the committed files byte for byte, and a test checks it.
Other seeds produce different corpora with the same planted failures found exactly.

## Limitations

- Terms are lowercase ASCII words with a plural-s strip; there is no real stemmer or language
  support beyond English.
- `fixed` chunks count words as tokens, not model tokens.
- Relevance is per document. A doc with several relevant passages counts once.
- Causes are heuristics with fixed precedence (split, wrong chunk, vocabulary, distractor).
- The bootstrap intervals describe question sampling only, not the variance of an embedding model.

## Project structure

```
src/rag_eval/
  cli.py          commands: compare, eval, chunks, demo
  corpus.py       loading docs and questions
  chunking.py     fixed, paragraph, sentence chunkers
  retrieval.py    BM25, TF-IDF, embeddings, RRF hybrid
  embed.py        OpenAI-compatible embeddings client (only network code)
  metrics.py      metrics and bootstrap intervals
  evaluate.py     the grid, ranking and failure causes
  outputs.py      text, JSON, CSV
  html_report.py  single-file HTML report (assets/ holds its HTML, CSS, JS)
  synth.py        seeded synthetic demo corpus
  showcase.py     builds examples/demo/out and docs/index.html
examples/demo/    committed demo inputs and outputs
docs/             GitHub Pages: the demo report and media
tools/            capture script for screenshots and the GIF
tests/            pytest suite
```

## Tests

```sh
pip install -e ".[dev]"
ruff check .
python -m pytest -q
```

The suite has **1229** tests (a test checks the collected count is at least that). Most are
parametrized: 521 are per-file hygiene checks and 262 run the chunker invariants over sample
texts and settings. The rest cover the metric math against hand-computed cases, BM25 and TF-IDF
scores, the bootstrap, the CLI commands and exit codes, the HTML escaping, the JavaScript term
rules against the Python ones, byte-for-byte demo regeneration, and the README's own numbers.
CI runs on Ubuntu and Windows with Python 3.11 and 3.14.

## License

MIT, copyright 2026 Chase Caicedo. See [LICENSE](LICENSE).
