"""Answer checker, cheap -> mid -> top escalation, cascade cost accounting, and the CLI route."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

from rag_router.cascade import check_answer, run_cascade
from rag_router.cli import main
from rag_router.config import Settings
from rag_router.cost_logger import CostLogger
from rag_router.gateway import TieredGateway
from rag_router.rag.features import extract_retrieval_features
from rag_router.schemas import (
    DocumentChunk,
    GenerationResult,
    ModelTier,
    RetrievalResult,
    ScoredChunk,
)

REPO = Path(__file__).resolve().parents[1]
QUERY = "What is the Pro plan rate limit?"
GROUNDED = "The Pro plan rate limit is 600 requests per minute [limits-02]."
COSTS = {ModelTier.CHEAP: 0.001, ModelTier.MID: 0.002, ModelTier.TOP: 0.01}


def _chunks() -> list[ScoredChunk]:
    chunk = DocumentChunk(
        chunk_id="limits-02#0",
        doc_id="limits-02",
        title="Rate limits",
        text="The Pro plan rate limit is 600 requests per minute. Extra calls cost $2 each.",
    )
    return [ScoredChunk(chunk=chunk, score=0.9, rank=1)]


def _retrieval() -> RetrievalResult:
    chunks = _chunks()
    features = extract_retrieval_features(QUERY, chunks, top_k=1)
    return RetrievalResult(query=QUERY, chunks=chunks, features=features, latency_ms=5.0)


def _generation(
    text: str, tier: ModelTier = ModelTier.CHEAP, finish_reason: str = "stop"
) -> GenerationResult:
    return GenerationResult(
        tier=tier,
        model=f"fake-{tier.value}",
        text=text,
        prompt_tokens=100,
        completion_tokens=20,
        total_tokens=120,
        prompt_cost_usd=0.0,
        completion_cost_usd=COSTS[tier],
        total_cost_usd=COSTS[tier],
        latency_ms=10.0,
        finish_reason=finish_reason,
    )


def _confidence(text: str, query: str = QUERY, finish_reason: str = "stop") -> float:
    return check_answer(
        query, _chunks(), _generation(text, finish_reason=finish_reason)
    ).confidence


class FakeGateway:
    """Returns one canned answer per tier and records the calls."""

    def __init__(self, answers: dict[ModelTier, str]) -> None:
        self.answers = answers
        self.calls: list[tuple[ModelTier, int, float]] = []

    def generate(
        self,
        prompt: str,
        *,
        tier: ModelTier,
        cascade_step: int,
        rag_latency_ms: float,
        **_: object,
    ) -> GenerationResult:
        self.calls.append((tier, cascade_step, rag_latency_ms))
        return _generation(self.answers[tier], tier)


@pytest.mark.parametrize(
    ("text", "finish_reason", "cause"),
    [
        ("The Pro plan rate limit is 950 requests per minute [limits-02].", "stop", "numbers"),
        ("The Pro plan rate limit is 600 per minute [limits-99].", "stop", "not retrieved"),
        ("The Pro plan rate limit is 600 requests per minute.", "stop", "Cites none"),
        ("The provided context does not mention the Pro plan rate limit.", "stop", "Declined"),
        (GROUNDED, "length", "cut off"),
        ("  ", "stop", "empty"),
    ],
)
def test_checker_ranks_flawed_answers_below_a_grounded_one(
    text: str, finish_reason: str, cause: str
) -> None:
    check = check_answer(QUERY, _chunks(), _generation(text, finish_reason=finish_reason))
    assert check.confidence < 0.7 < _confidence(GROUNDED)
    assert cause in check.reason


def test_checker_accepts_calculations_small_talk_and_justified_abstention() -> None:
    worked = "Extra calls cost $2 each, so 35 extra calls cost 35 × $2 = $70 [limits-02]."
    assert _confidence(worked, "What do 35 extra calls cost?") > 0.7
    # LaTeX brackets are not citations, and `{,}` is a thousands separator
    latex = "Extra calls cost $2 each [limits-02].\n\\[ 600 \\times \\$2 = \\$1{,}200 \\]"
    check = check_answer("What do 600 extra calls cost?", _chunks(), _generation(latex))
    assert check.signals["invented_citations"] == 0.0
    assert check.signals["number_support"] == 1.0

    assert _confidence("Hello! How can I help you today?", "Hi there!") > 0.9
    declined = "The provided context does not contain information about SAML."
    assert _confidence(declined, "How do I configure SAML sign-on with Okta?") > 0.7


def test_cascade_stops_at_cheap_when_confident() -> None:
    gateway = FakeGateway({ModelTier.CHEAP: GROUNDED})
    result = run_cascade(gateway, QUERY, _retrieval())  # type: ignore[arg-type]
    assert [s.tier for s in result.steps] == [ModelTier.CHEAP]
    assert not result.final.escalated
    assert result.total_cost_usd == COSTS[ModelTier.CHEAP]


def test_cascade_reaches_top_keeps_it_and_sums_costs() -> None:
    gateway = FakeGateway(dict.fromkeys(ModelTier, ""))
    result = run_cascade(gateway, QUERY, _retrieval())  # type: ignore[arg-type]
    assert [s.escalated for s in result.steps] == [True, True, False]
    assert result.final.tier is ModelTier.TOP
    assert result.total_cost_usd == pytest.approx(sum(COSTS.values()))
    assert result.total_latency_ms == pytest.approx(30.0)
    # Retrieval ran once, so only the first call carries its latency
    assert gateway.calls == [
        (ModelTier.CHEAP, 0, 5.0),
        (ModelTier.MID, 1, 0.0),
        (ModelTier.TOP, 2, 0.0),
    ]

    never = run_cascade(gateway, QUERY, _retrieval(), threshold=0.0)  # type: ignore[arg-type]
    assert len(never.steps) == 1


def test_cascade_keeps_the_last_answer_when_a_stronger_tier_fails() -> None:
    gateway = FakeGateway({ModelTier.CHEAP: ""})  # MID raises KeyError
    result = run_cascade(gateway, QUERY, _retrieval())  # type: ignore[arg-type]
    assert [s.escalated for s in result.steps] == [False]
    assert result.interrupted_by == "KeyError"
    with pytest.raises(KeyError):
        run_cascade(FakeGateway({}), QUERY, _retrieval())  # type: ignore[arg-type]


def test_cost_log_counts_the_baseline_once_per_cascade(tmp_path: Path) -> None:
    settings = Settings(cost_log_path=tmp_path / "cost.jsonl")
    logger = CostLogger(settings.cost_log_path)
    gateway = TieredGateway(settings=settings, cost_logger=logger, dry_run=True)
    result = run_cascade(gateway, QUERY, _retrieval(), threshold=1.0)

    records = logger.read_all()
    assert [r.cascade_step for r in records] == [0, 1, 2]
    top = settings.tier_spec(ModelTier.TOP).pricing
    summary = logger.summarize(
        top_pricing=top, cheap_pricing=settings.tier_spec(ModelTier.CHEAP).pricing
    )
    first = records[0]
    one_top_call = top.compute_cost(first.prompt_tokens, first.completion_tokens)[2]
    assert summary.always_top_cost_usd == pytest.approx(one_top_call)
    assert summary.actual_cost_usd == pytest.approx(result.total_cost_usd)
    assert summary.savings_vs_top_usd < 0


def test_cli_cascade_query_and_negative_savings_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("CORPUS_PATH", str(REPO / "data" / "sample_corpus" / "corpus.jsonl"))
    monkeypatch.chdir(tmp_path)
    query = ["query", QUERY, "--router", "cascade", "--dry-run", "--backend", "tfidf"]

    assert main([*query, "--threshold", "1"]) == 0
    out = capsys.readouterr().out
    assert "Cascade Attempts" in out and "after 3 attempt(s)" in out
    assert main(["stats"]) == 0
    out = capsys.readouterr().out
    assert "Overspent vs TOP" in out and "$-" not in out

    assert main([*query, "--threshold", "0"]) == 0
    assert "after 1 attempt(s)" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        main([*query, "--threshold", "1.5"])


def test_cascade_import_stays_light() -> None:
    code = (
        "import sys, rag_router.cascade; "
        "print([m for m in ('litellm', 'rag_router.labeling') if m in sys.modules])"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.strip() == "[]"
