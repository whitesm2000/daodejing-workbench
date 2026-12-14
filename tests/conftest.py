"""Shared fixtures for the Milestone 2 tests. Everything runs offline: sockets are blocked and no API key
variables are visible to the code under test."""
from __future__ import annotations

import socket
from pathlib import Path

import pytest

from ddj_workbench import build_db

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "processed" / "daodejing.sqlite"


@pytest.fixture(autouse=True)
def _offline(monkeypatch):
    """Fail loudly on any network connection and hide LLM provider keys."""
    def refuse(self, *a, **k):
        raise AssertionError("network access attempted in an offline test")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY"):
        monkeypatch.delenv(k, raising=False)


@pytest.fixture(scope="session")
def corpus_db(tmp_path_factory) -> Path:
    """The local sqlite build when present, else a throwaway build (never touches data/processed)."""
    if DB.exists():
        return DB
    out = tmp_path_factory.mktemp("processed_m2")
    build_db.build(RAW, out)
    return out / "daodejing.sqlite"


@pytest.fixture(scope="session")
def retriever(corpus_db):
    from ddj_workbench.retrieval import LexicalHybridRetriever

    return LexicalHybridRetriever(corpus_db)


@pytest.fixture(scope="session")
def verifier(corpus_db):
    from ddj_workbench.verifier import Verifier

    v = Verifier(corpus_db)
    yield v
    v.close()


@pytest.fixture(scope="session")
def synthesizer(corpus_db, retriever):
    from ddj_workbench.synthesize import Synthesizer

    s = Synthesizer(corpus_db, retriever=retriever)
    yield s
    s.close()
