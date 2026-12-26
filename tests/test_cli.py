"""CLI output and the errors it reports without a traceback."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from rag_router.cli import build_parser, main

CORPUS = Path(__file__).resolve().parents[1] / "data" / "sample_corpus" / "corpus.jsonl"
QUESTION = "What is the Pro plan rate limit?"


@pytest.fixture(autouse=True)
def _workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("CORPUS_PATH", str(CORPUS))
    monkeypatch.setenv("EMBEDDING_BACKEND", "tfidf")
    monkeypatch.chdir(tmp_path)


@pytest.mark.parametrize("command", ["query", "compare-tiers"])
def test_answers_keep_their_citations(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], command: str
) -> None:
    """Rich would otherwise drop `[limits-02]` as a style and fail on `[/v1/keys]`."""
    monkeypatch.setenv("GROQ_API_KEY", "gsk_test")
    monkeypatch.setattr("rag_router.cli.console.width", 200)
    answer = SimpleNamespace(message=SimpleNamespace(content="600 RPM [limits-02] [/v1/keys]"))
    response = SimpleNamespace(choices=[answer], usage=None)
    with patch("litellm.completion", return_value=response):
        assert main([command, QUESTION]) == 0
    assert "600 RPM [limits-02] [/v1/keys]" in capsys.readouterr().out


def test_index_from_another_backend_is_explained(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["ingest"]) == 0
    manifest = Path("data/index/manifest.json")
    manifest.write_text(manifest.read_text().replace("tfidf:2048", "fastembed:other"))
    capsys.readouterr()

    assert main(["query", QUESTION, "--dry-run"]) == 1
    out = " ".join(capsys.readouterr().out.split())
    assert "fastembed:other" in out
    assert "rag-router ingest --backend tfidf" in out


@pytest.mark.parametrize(
    ("argv", "message"),
    [
        (["ingest", "--corpus", "missing.jsonl"], "Corpus file not found"),
        (["evaluate"], "build-dataset"),
    ],
)
def test_missing_files_are_reported(
    capsys: pytest.CaptureFixture[str], argv: list[str], message: str
) -> None:
    assert main(argv) == 1
    assert message in capsys.readouterr().out


def test_empty_port_uses_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("PORT", "")
    assert build_parser().parse_args(["serve"]).port == 8000
    monkeypatch.setenv("PORT", "9000")
    assert build_parser().parse_args(["serve"]).port == 9000
