"""The embedding client, with a fake transport: no test opens a socket."""

import json

import pytest

from rag_eval import embed
from rag_eval.corpus import InputError
from rag_eval.embed import EmbeddingClient, endpoint


@pytest.mark.parametrize("url,want", [
    ("http://localhost:11434", "http://localhost:11434/v1/embeddings"),
    ("http://localhost:11434/", "http://localhost:11434/v1/embeddings"),
    ("http://localhost:11434/v1", "http://localhost:11434/v1/embeddings"),
    ("http://localhost:11434/v1/", "http://localhost:11434/v1/embeddings"),
    ("https://127.0.0.1:8080/api/v1", "https://127.0.0.1:8080/api/v1/embeddings"),
    ("http://localhost:1234/v1/embeddings", "http://localhost:1234/v1/embeddings"),
])
def test_endpoint(url, want):
    assert endpoint(url) == want


@pytest.mark.parametrize("url", ["localhost:11434", "ftp://x/v1", "file:///etc", "http://",
                                 ""])
def test_endpoint_rejects(url):
    with pytest.raises(InputError, match="http"):
        endpoint(url)


class Fake:
    def __init__(self, reply=None, fail=None):
        self.calls = []
        self.reply = reply
        self.fail = fail

    def __call__(self, url, body, headers, timeout):
        self.calls.append((url, json.loads(body), headers, timeout))
        if self.fail:
            raise self.fail
        if self.reply is not None:
            return self.reply
        inputs = json.loads(body)["input"]
        data = [{"index": i, "embedding": [float(len(t)), 1.0]} for i, t in enumerate(inputs)]
        return json.dumps({"data": list(reversed(data))}).encode()


def test_batches_and_order():
    f = Fake()
    c = EmbeddingClient("http://localhost:11434", model="m", batch=2, post=f)
    vecs = c(["a", "bb", "ccc"])
    assert vecs == [[1.0, 1.0], [2.0, 1.0], [3.0, 1.0]]
    assert [len(x[1]["input"]) for x in f.calls] == [2, 1] and c.calls == 2
    url, body, headers, timeout = f.calls[0]
    assert url.endswith("/v1/embeddings") and body["model"] == "m"
    assert "Authorization" not in headers and timeout == 60.0


def test_api_key_header():
    f = Fake()
    EmbeddingClient("http://localhost:1", api_key="k", post=f)(["x"])
    assert f.calls[0][2]["Authorization"] == "Bearer k"


@pytest.mark.parametrize("reply", [b"not json", b'{"nope": 1}', b'{"data": [{"x": 1}]}',
                                   b'{"data": [{"embedding": ["a"]}]}'])
def test_bad_replies(reply):
    c = EmbeddingClient("http://localhost:1", post=Fake(reply=reply))
    with pytest.raises(InputError, match="unexpected reply"):
        c(["x"])


def test_wrong_count():
    reply = json.dumps({"data": [{"embedding": [1.0]}]}).encode()
    c = EmbeddingClient("http://localhost:1", post=Fake(reply=reply))
    with pytest.raises(InputError, match="returned 1 vectors for 2"):
        c(["x", "y"])


def test_network_error():
    c = EmbeddingClient("http://localhost:1", post=Fake(fail=OSError("refused")))
    with pytest.raises(InputError, match="failed: refused"):
        c(["x"])


def test_bad_batch():
    with pytest.raises(InputError, match="batch"):
        EmbeddingClient("http://localhost:1", batch=0)


def test_default_transport_is_urllib(monkeypatch):
    seen = {}

    class Resp:
        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def read(self):
            return b'{"data": [{"embedding": [0.5]}]}'

    def fake_urlopen(req, timeout):
        seen["url"] = req.full_url
        seen["method"] = req.get_method()
        return Resp()

    monkeypatch.setattr(embed.urllib.request, "urlopen", fake_urlopen)
    assert EmbeddingClient("http://localhost:9")(["x"]) == [[0.5]]
    assert seen == {"url": "http://localhost:9/v1/embeddings", "method": "POST"}
