"""The published v1 run stays frozen and replayable while new labels go to v2."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

import pytest

from rag_router.cli import main
from rag_router.dataset import BenchmarkItem, BenchmarkPaths
from rag_router.eval.frontier import AnswerCache
from rag_router.eval.policies import join_labels
from rag_router.jsonl import read_jsonl
from rag_router.labeling.schemas import OracleLabel
from rag_router.rag.prompts import RAG_SYSTEM_PROMPT, RAG_SYSTEM_PROMPT_V1

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "data" / "benchmark"


def test_runs_and_results_never_share_a_directory() -> None:
    paths = BenchmarkPaths(root=Path("b"))
    assert paths.runs("v1") == Path("b/runs/live")
    assert paths.runs("v2") == Path("b/runs/v2")
    assert paths.runs("v2", dry_run=True) == Path("b/runs/dry-run")
    assert paths.results("v1") == Path("b/results")
    assert paths.results("v2") == Path("b/results/v2")


def test_saved_v1_answers_are_still_found() -> None:
    items = read_jsonl(BENCHMARK / "queries.jsonl", BenchmarkItem)
    run_dir = BENCHMARK / "runs" / "live"
    rows = join_labels(items, read_jsonl(run_dir / "labels.jsonl", OracleLabel))
    assert len(rows) == 111
    cache = AnswerCache(run_dir, RAG_SYSTEM_PROMPT_V1)
    assert all(len(cache.lookup(row)[1]) == 3 for row in rows)
    with pytest.raises(ValueError, match="do not match"):
        AnswerCache(run_dir, RAG_SYSTEM_PROMPT).lookup(rows[0])


@pytest.fixture
def bench(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    root = tmp_path / "benchmark"
    root.mkdir()
    for name in ("queries.jsonl", "corpus.jsonl"):
        (root / name).symlink_to(BENCHMARK / name)
    monkeypatch.chdir(tmp_path)
    return ["--benchmark-dir", str(root)]


def test_live_labeling_needs_a_chosen_judge(
    bench: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    with patch("litellm.completion") as call:
        assert main(["label", *bench, "--backend", "tfidf", "--limit", "1"]) == 1
    call.assert_not_called()
    assert "JUDGE_MODEL" in capsys.readouterr().out


def test_live_labeling_writes_only_to_v2(
    bench: list[str], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("JUDGE_MODEL", "openrouter/vendor/independent-judge")
    # No API key, so the run stops before its first call but after choosing a directory
    assert main(["label", *bench, "--backend", "tfidf", "--limit", "1"]) == 1
    runs = tmp_path / "benchmark" / "runs"
    assert [p.name for p in runs.iterdir()] == ["v2"]


def test_v2_commands_do_not_fall_back_to_v1_labels(
    bench: list[str], capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["evaluate", *bench, "--run", "v2"]) == 1
    assert main(["train", *bench, "--run", "v2"]) == 1
