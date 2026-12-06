"""A client for an OpenAI-compatible /v1/embeddings endpoint, stdlib urllib only.

It is only ever constructed when the user passes --embed-url. Nothing in the demo, the tests
or the default config reaches the network: the tests pass a fake `post` function instead.
"""

from __future__ import annotations

import json
import urllib.request
from collections.abc import Callable
from dataclasses import dataclass
from urllib.parse import urlsplit

from .corpus import InputError

Post = Callable[[str, bytes, dict[str, str], float], bytes]


def urllib_post(url: str, body: bytes, headers: dict[str, str], timeout: float) -> bytes:
    req = urllib.request.Request(url, data=body, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as resp:  # scheme checked in endpoint()
        return bytes(resp.read())


def endpoint(url: str) -> str:
    """Accept a base URL (http://localhost:11434 or .../v1) or the full embeddings URL."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.netloc:
        raise InputError(f"--embed-url must be an http(s) URL, not {url!r}")
    path = parts.path.rstrip("/")
    if path.endswith("/embeddings"):
        return url
    if not path.endswith("/v1"):
        path += "/v1"
    return f"{parts.scheme}://{parts.netloc}{path}/embeddings"


@dataclass
class EmbeddingClient:
    url: str
    model: str = "nomic-embed-text"
    batch: int = 32
    timeout: float = 60.0
    api_key: str | None = None
    post: Post | None = None
    calls: int = 0

    def __post_init__(self) -> None:
        self.url = endpoint(self.url)
        if self.batch < 1:
            raise InputError("embedding batch size must be at least 1")

    def __call__(self, texts: list[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for i in range(0, len(texts), self.batch):
            out.extend(self._one(texts[i:i + self.batch]))
        return out

    def _one(self, texts: list[str]) -> list[list[float]]:
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        body = json.dumps({"model": self.model, "input": texts}).encode("utf-8")
        self.calls += 1
        try:
            raw = (self.post or urllib_post)(self.url, body, headers, self.timeout)
        except OSError as e:
            raise InputError(f"embedding request to {self.url} failed: {e}") from None
        try:
            data = json.loads(raw)
            rows = sorted(data["data"], key=lambda r: r.get("index", 0))
            vecs = [[float(x) for x in r["embedding"]] for r in rows]
        except (ValueError, KeyError, TypeError) as e:
            raise InputError(f"embedding endpoint gave an unexpected reply: {e}") from None
        if len(vecs) != len(texts):
            raise InputError(f"embedding endpoint returned {len(vecs)} vectors "
                             f"for {len(texts)} inputs")
        return vecs
