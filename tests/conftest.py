"""Shared fixtures: one seeded synthetic corpus and its report per test session."""

import pytest

from rag_eval import showcase, synth


@pytest.fixture(scope="session")
def demo_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("demo")
    synth.generate(d)
    return d


@pytest.fixture(scope="session")
def demo_built():
    return synth.build()


@pytest.fixture(scope="session")
def demo_run(demo_dir):
    return showcase.run(demo_dir)


@pytest.fixture(scope="session")
def demo_report(demo_run):
    return demo_run[0]


@pytest.fixture(scope="session")
def demo_texts(demo_run):
    return demo_run[1]


@pytest.fixture(scope="session")
def demo_questions(demo_report):
    return {q["id"]: q for q in demo_report["questions"]}


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """No test may reach an embedding endpoint: tests pass fake transports instead."""
    from rag_eval import embed

    def refuse(*args, **kwargs):
        raise AssertionError("a test tried to open a network connection")

    monkeypatch.setattr(embed.urllib.request, "urlopen", refuse)
