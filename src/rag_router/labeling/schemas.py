"""Records cached by the labeling pipeline."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

from rag_router.schemas import GenerationResult, ModelTier, RetrievalFeatures, RetrievalResult

PASS_THRESHOLD = 0.8


class RetrievalRecord(BaseModel):
    query_id: str
    index_key: str
    retrieval: RetrievalResult


class CompletionRecord(BaseModel):
    query_id: str
    tier: ModelTier
    prompt_hash: str
    generation: GenerationResult


class Judgment(BaseModel):
    """Quality verdict for one answer, produced by rules, the LLM judge, or a dry-run simulation."""

    query_id: str
    tier: ModelTier
    answer_hash: str
    method: Literal["rule", "judge", "simulated"]
    correctness: float = Field(ge=0.0, le=1.0)
    faithfulness: float = Field(ge=0.0, le=1.0)
    reason: str = ""
    judge_model: str | None = None


class TierOutcome(BaseModel):
    """Everything the evaluator needs to replay one tier's answer at zero API cost."""

    quality: float
    passed: bool
    method: str
    cost_usd: float
    latency_ms: float
    has_valid_citation: bool
    truncated: bool
    token_f1: float


class OracleLabel(BaseModel):
    query_id: str
    oracle_tier: ModelTier
    any_tier_passed: bool
    outcomes: dict[ModelTier, TierOutcome]
    features: RetrievalFeatures
    dry_run: bool = False
