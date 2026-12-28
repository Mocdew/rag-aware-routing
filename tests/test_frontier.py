"""Cascade replay, threshold tuning, Pareto flags and the frontier outputs."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np
import pytest

from rag_router.cascade.engine import CASCADE_NAME
from rag_router.cascade.schemas import AnswerCheck
from rag_router.cli import main
from rag_router.dataset.schemas import BenchmarkItem, QueryKind
from rag_router.eval import frontier
from rag_router.eval.frontier import (
    AnswerCache,
    build_frontier,
    cascade_ranks,
    mark_frontier,
    score_point,
    tuned_cascade_threshold,
)
from rag_router.eval.frontier_chart import render_svg
from rag_router.eval.frontier_schemas import FrontierPoint, FrontierReport
from rag_router.eval.policies import LabeledQuery, to_training_examples
from rag_router.jsonl import append_jsonl
from rag_router.labeling.runner import text_hash
from rag_router.labeling.schemas import (
    CompletionRecord,
    OracleLabel,
    RetrievalRecord,
    TierOutcome,
)
from rag_router.rag.features import extract_retrieval_features
from rag_router.rag.prompts import RAG_SYSTEM_PROMPT, format_rag_prompt
from rag_router.routers import QueryMLRouter, RAGAwareRouter
from rag_router.schemas import (
    DocumentChunk,
    GenerationResult,
    ModelTier,
    RetrievalResult,
    ScoredChunk,
)

REPO = Path(__file__).resolve().parents[1]
COSTS = (1.0, 2.0, 10.0)
SVG = "{http://www.w3.org/2000/svg}"


@pytest.fixture(autouse=True)
def _one_fold_assignment(monkeypatch: pytest.MonkeyPatch) -> None:
    """Repeats only steady the comparison, and are slow."""
    monkeypatch.setattr(frontier, "CV_REPEATS", 1)


def _retrieval(query: str, score: float = 0.8) -> RetrievalResult:
    chunk = DocumentChunk(chunk_id="d#0", doc_id="d", title="Doc", text=f"Text {score}")
    chunks = [ScoredChunk(chunk=chunk, score=score, rank=1)]
    features = extract_retrieval_features(query, chunks, top_k=1)
    return RetrievalResult(query=query, chunks=chunks, features=features, latency_ms=1.0)


def _row(idx: int, passed: tuple[bool, bool, bool], score: float = 0.8) -> LabeledQuery:
    query = f"Question {idx}?"
    item = BenchmarkItem(
        query_id=f"q{idx}",
        query=query,
        kind=QueryKind.FAQ,
        difficulty_bucket=QueryKind.FAQ.bucket,
        source="nexus",
        reference_answer="x",
        group_id=f"g{idx}",
    )
    outcomes = {
        tier: TierOutcome(
            quality=float(ok),
            passed=ok,
            method="rule",
            cost_usd=cost,
            latency_ms=cost * 100,
            has_valid_citation=True,
            truncated=False,
            token_f1=0.0,
        )
        for tier, ok, cost in zip(ModelTier, passed, COSTS, strict=True)
    }
    oracle = next((t for t in ModelTier if outcomes[t].passed), ModelTier.CHEAP)
    label = OracleLabel(
        query_id=item.query_id,
        oracle_tier=oracle,
        any_tier_passed=any(passed),
        outcomes=outcomes,
        features=_retrieval(query, score).features,
    )
    return LabeledQuery(item, label)


def _cache_answer(
    run_dir: Path, row: LabeledQuery, tier: ModelTier, *, score: float, text: str, cost: float
) -> None:
    retrieval = _retrieval(row.item.query, score)
    prompt = format_rag_prompt(row.item.query, retrieval.chunks)
    generation = GenerationResult(
        tier=tier,
        model="m",
        text=text,
        prompt_tokens=1,
        completion_tokens=1,
        total_tokens=2,
        prompt_cost_usd=0.0,
        completion_cost_usd=cost,
        total_cost_usd=cost,
        latency_ms=1.0,
    )
    append_jsonl(
        run_dir / "completions.jsonl",
        CompletionRecord(
            query_id=row.item.query_id,
            tier=tier,
            prompt_hash=text_hash(RAG_SYSTEM_PROMPT, prompt),
            generation=generation,
        ),
    )


def _cache_retrieval(run_dir: Path, row: LabeledQuery, index_key: str, score: float) -> None:
    record = RetrievalRecord(
        query_id=row.item.query_id,
        index_key=index_key,
        retrieval=_retrieval(row.item.query, score),
    )
    append_jsonl(run_dir / "retrievals.jsonl", record)


def _cache_row(run_dir: Path, row: LabeledQuery) -> None:
    _cache_retrieval(run_dir, row, "k", 0.8)
    for tier, cost in zip(ModelTier, COSTS, strict=True):
        _cache_answer(run_dir, row, tier, score=0.8, text=tier.value, cost=cost)


def _point(cost: float, pass_rate: float, **changes: object) -> FrontierPoint:
    values = {
        "strategy": "fixed",
        "label": "Always cheap",
        "threshold": None,
        "tuned": False,
        "pass_rate": pass_rate,
        "pass_rate_ci": (0.0, 1.0),
        "avg_quality": pass_rate,
        "cost_per_query_usd": cost,
        "savings_vs_top_pct": 0.0,
        "avg_latency_ms": 1.0,
        "avg_calls": 1.0,
        "tier_share": dict.fromkeys(ModelTier, 0.0),
        "on_frontier": False,
    }
    return FrontierPoint(**{**values, **changes})


def test_cascade_pays_for_every_attempt() -> None:
    rows = [
        _row(0, (True, True, True)),
        _row(1, (False, True, True)),
        _row(2, (True, False, False)),
    ]
    confidence = np.array([[0.7, 0.0, 0.0], [0.2, 0.9, 0.0], [0.1, 0.1, 0.1]])
    ranks = cascade_ranks(confidence, 0.7)  # Reaching the threshold exactly is enough
    assert ranks.tolist() == [0, 1, 2]
    assert cascade_ranks(confidence, 0.0).tolist() == [0, 0, 0]

    point = score_point(rows, ranks, strategy=CASCADE_NAME, label="Cascade", threshold=0.7)
    assert point.cost_per_query_usd == pytest.approx((1 + 3 + 13) / 3)
    assert point.avg_latency_ms == pytest.approx(1700 / 3, abs=0.01)
    assert point.pass_rate == pytest.approx(2 / 3, abs=1e-4)  # The third final answer is worse
    assert point.avg_calls == 2.0
    assert point.savings_vs_top_pct == pytest.approx((1 - 17 / 30) * 100, abs=0.01)

    routed = score_point(rows, ranks, strategy="router-v2-query-ml", label="v2", threshold=0.7)
    assert routed.cost_per_query_usd == pytest.approx(13 / 3)
    assert routed.avg_calls == 1.0


def test_pareto_flags_keep_ties() -> None:
    points = [
        _point(1.0, 0.5),
        _point(1.0, 0.5),
        _point(1.0, 0.4),  # Same cost, worse
        _point(2.0, 0.5),  # Same quality, dearer
        _point(3.0, 0.9),
        _point(4.0, 0.8),
    ]
    flags = [p.on_frontier for p in mark_frontier(points)]
    assert flags == [True, True, False, False, True, False]


def test_untuned_sweep_points_do_not_shape_the_frontier() -> None:
    tuned = _point(2.0, 0.6, threshold=0.7, tuned=True)
    lucky = _point(1.0, 0.9, threshold=0.4)
    assert [p.on_frontier for p in mark_frontier([tuned, lucky])] == [True, False]


def test_cache_picks_the_answers_behind_the_label(tmp_path: Path) -> None:
    row = _row(0, (True, True, True), score=0.8)
    for index_key, score in (("old", 0.5), ("used", 0.8), ("new", 0.6)):
        _cache_retrieval(tmp_path, row, index_key, score)
    for tier, cost in zip(ModelTier, COSTS, strict=True):
        _cache_answer(tmp_path, row, tier, score=0.8, text="cut off", cost=99.0)
        _cache_answer(tmp_path, row, tier, score=0.8, text="right", cost=cost)
        _cache_answer(tmp_path, row, tier, score=0.6, text="other context", cost=cost)

    retrieval, answers = AnswerCache(tmp_path).lookup(row)
    assert retrieval.chunks[0].score == 0.8
    assert [a.text for a in answers] == ["right"] * 3
    assert [a.tier for a in answers] == list(ModelTier)

    with pytest.raises(ValueError, match="rag-router label"):
        AnswerCache(tmp_path).lookup(_row(1, (True, True, True)))
    _cache_answer(tmp_path, row, ModelTier.MID, score=0.8, text="newer than label", cost=5.0)
    _, answers = AnswerCache(tmp_path).lookup(row)
    assert [a.text for a in answers] == ["right"] * 3


def test_cascade_threshold_is_tuned_on_training_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Training wants escalation at 0.4 confidence; the test split alone would never escalate."""
    train = [_row(i, (i % 2 == 0, True, True)) for i in range(20)]
    test = [_row(i, (True, True, True)) for i in range(100, 110)]
    for row in [*train, *test]:
        _cache_row(tmp_path, row)
    weak = {r.item.query for r in train if not r.label.outcomes[ModelTier.CHEAP].passed}
    weak |= {r.item.query for r in test}

    def fake_check(query: str, chunks: list, generation: GenerationResult) -> AnswerCheck:
        low = generation.tier is ModelTier.CHEAP and query in weak
        return AnswerCheck(confidence=0.4 if low else 0.9, reason="fake")

    monkeypatch.setattr(frontier, "check_answer", fake_check)
    examples = to_training_examples(train)
    v2, oof, _ = QueryMLRouter.train(examples)
    v3, _ = RAGAwareRouter.train(examples, query_router=v2, v2_oof_proba=oof)
    models = tmp_path / "models"
    v3.save(models)

    paths = {"total": 10, "train_total": 20, "run_dir": tmp_path, "models_dir": models}
    report = build_frontier(test, train, **paths)
    assert tuned_cascade_threshold(report) == 0.45
    assert tuned_cascade_threshold(build_frontier(test, test, **paths)) == 0.0

    tuned = {p.strategy: p.threshold for p in report.points if p.tuned}
    assert tuned == {v2.name: v2.threshold, v3.name: v3.threshold, CASCADE_NAME: 0.45}
    assert not report.dry_run
    with pytest.raises(ValueError, match="cost weight"):
        build_frontier(test, train, cost_weight=0.9, **paths)


def test_svg_is_valid_and_escaped() -> None:
    points = [
        _point(0.0001, 0.5, label="Always <cheap> & quick", on_frontier=True),
        _point(0.0, 1.0, strategy="cascade", label="Cascade @ 0.70", threshold=0.7, tuned=True),
    ]
    counts = {"test_queries_labeled": 5, "test_queries_total": 5, "train_queries_labeled": 5}
    counts["queries_total"] = 10
    for dry_run in (True, False):
        report = FrontierReport(dry_run=dry_run, cost_weight=0.3, points=points, **counts)
        svg = render_svg(report)
        root = ET.fromstring(svg)
        assert root.find(f"{SVG}title") is not None and root.find(f"{SVG}desc") is not None
        assert "Always <cheap> & quick" in [t.text for t in root.iter(f"{SVG}text")]
        assert ("simulated" in svg.lower()) is dry_run
        assert "<style" not in svg
    # One free point only: no cost range to scale by
    single = report.model_copy(update={"points": points[1:]})
    ET.fromstring(render_svg(single))


def test_cli_frontier_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "benchmark"
    root.mkdir()
    for name in ("queries.jsonl", "corpus.jsonl"):
        (root / name).symlink_to(REPO / "data" / "benchmark" / name)
    monkeypatch.setenv("CORPUS_PATH", str(REPO / "data" / "sample_corpus" / "corpus.jsonl"))
    monkeypatch.chdir(tmp_path)
    bench = ["--benchmark-dir", str(root), "--dry-run"]
    models = ["--models-dir", str(tmp_path / "models")]

    assert main(["frontier", *bench, *models]) == 1  # nothing labeled
    assert main(["label", *bench, "--backend", "tfidf", "--limit", "120"]) == 0
    assert main(["frontier", *bench, *models]) == 1  # nothing trained
    assert main(["train", *bench, *models]) == 0
    capsys.readouterr()
    assert main(["frontier", *bench, *models]) == 0
    assert "--router cascade" in " ".join(capsys.readouterr().out.split())

    results = root / "results"
    assert {p.name for p in results.iterdir()} == {
        f"frontier-dry-run.{suffix}" for suffix in ("json", "md", "svg")
    }
    report = FrontierReport.model_validate(
        json.loads((results / "frontier-dry-run.json").read_text())
    )
    assert report.dry_run
    assert len({p.strategy for p in report.points}) == 5
    assert sum(p.tuned for p in report.points) == 3
    assert any(p.on_frontier for p in report.points)
    cascade = [p for p in report.points if p.strategy == CASCADE_NAME]
    always_cheap = next(p for p in report.points if p.label == "Always cheap")
    assert cascade[0].threshold == 0.0
    assert cascade[0].cost_per_query_usd == always_cheap.cost_per_query_usd
    assert "simulated" in (results / "frontier-dry-run.md").read_text()
    ET.parse(results / "frontier-dry-run.svg")
