"""Regenerate examples/demo/** and docs/index.html from the seeded synthetic corpus.

    python tools/make_examples.py
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from rag_eval.showcase import build  # noqa: E402

if __name__ == "__main__":
    report = build(ROOT)
    best = report["ranking"][0]
    print(f"wrote examples/demo and docs/index.html: best {best['config']} "
          f"{best['value']:.3f}, {len(report['failures']['every_config_misses'])} missed by all")
