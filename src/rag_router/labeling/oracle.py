"""Turn judgments into per-tier outcomes and an oracle tier."""

from __future__ import annotations

from rag_router.answer_text import cited_doc_ids
from rag_router.dataset.schemas import BenchmarkItem, QueryKind
from rag_router.labeling.checks import token_f1
from rag_router.labeling.schemas import (
    PASS_THRESHOLD,
    CompletionRecord,
    Judgment,
    OracleLabel,
    TierOutcome,
)
from rag_router.schemas import ModelTier, RetrievalResult

MISSING_CITATION_PENALTY = 0.1


def score_outcome(
    item: BenchmarkItem,
    retrieval: RetrievalResult,
    completion: CompletionRecord,
    judgment: Judgment,
    *,
    threshold: float = PASS_THRESHOLD,
) -> TierOutcome:
    """Quality = min(correctness, faithfulness), minus a small penalty for a missing citation.

    The penalty lowers average quality but cannot fail a fully correct, faithful answer.
    """
    gen = completion.generation
    has_citation = bool(cited_doc_ids(gen.text) & {c.chunk.doc_id for c in retrieval.chunks})
    needs_citation = not item.is_unanswerable and item.kind is not QueryKind.CHITCHAT
    quality = min(judgment.correctness, judgment.faithfulness)
    if needs_citation and not has_citation and judgment.method != "simulated":
        quality = max(0.0, quality - MISSING_CITATION_PENALTY)
    return TierOutcome(
        quality=round(quality, 4),
        passed=quality >= threshold,
        method=judgment.method,
        cost_usd=gen.total_cost_usd,
        latency_ms=gen.latency_ms,
        has_valid_citation=has_citation,
        truncated=gen.finish_reason == "length",
        token_f1=round(token_f1(gen.text, item.reference_answer), 4),
    )


def assign_oracle_tier(outcomes: dict[ModelTier, TierOutcome]) -> tuple[ModelTier, bool]:
    """Cheapest passing tier; if none pass, the best-scoring tier with ties going cheaper."""
    ordered = sorted(outcomes, key=lambda t: t.rank)
    for tier in ordered:
        if outcomes[tier].passed:
            return tier, True
    return max(ordered, key=lambda t: (outcomes[t].quality, -t.rank)), False


def make_label(
    item: BenchmarkItem,
    retrieval: RetrievalResult,
    completions: dict[ModelTier, CompletionRecord],
    judgments: dict[ModelTier, Judgment],
) -> OracleLabel:
    outcomes = {
        tier: score_outcome(item, retrieval, completions[tier], judgments[tier])
        for tier in ModelTier
    }
    tier, any_passed = assign_oracle_tier(outcomes)
    return OracleLabel(
        query_id=item.query_id,
        oracle_tier=tier,
        any_tier_passed=any_passed,
        outcomes=outcomes,
        features=retrieval.features,
        dry_run=any(c.generation.dry_run for c in completions.values()),
    )
