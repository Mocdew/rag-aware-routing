"""Typed data models for tiers, RAG chunks, retrieval features, and cost logs."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


class ModelTier(str, Enum):
    """Three-tier model hierarchy ordered from cheapest to strongest."""

    CHEAP = "cheap"
    MID = "mid"
    TOP = "top"

    @property
    def rank(self) -> int:
        return {ModelTier.CHEAP: 0, ModelTier.MID: 1, ModelTier.TOP: 2}[self]

    def next_tier(self) -> ModelTier | None:
        """Return the next stronger tier for cascade escalation, or None if already TOP."""
        order = [ModelTier.CHEAP, ModelTier.MID, ModelTier.TOP]
        idx = self.rank
        return order[idx + 1] if idx + 1 < len(order) else None


class TierPricing(BaseModel):
    """Per-million-token USD pricing for a model tier."""

    input_usd_per_1m: float = Field(ge=0.0)
    output_usd_per_1m: float = Field(ge=0.0)

    def compute_cost(self, prompt_tokens: int, completion_tokens: int) -> tuple[float, float, float]:
        """Return (prompt_cost_usd, completion_cost_usd, total_cost_usd)."""
        prompt_cost = (max(0, prompt_tokens) / 1_000_000.0) * self.input_usd_per_1m
        completion_cost = (max(0, completion_tokens) / 1_000_000.0) * self.output_usd_per_1m
        return prompt_cost, completion_cost, prompt_cost + completion_cost


class TierSpec(BaseModel):
    """Configuration for a single model tier."""

    tier: ModelTier
    model: str
    pricing: TierPricing
    max_tokens: int = 1024
    temperature: float = 0.1


class Document(BaseModel):
    """A raw source document in the RAG corpus."""

    doc_id: str
    title: str
    category: str = "general"
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class DocumentChunk(BaseModel):
    """An indexed chunk split from a source Document."""

    chunk_id: str
    doc_id: str
    title: str
    category: str = "general"
    chunk_index: int = 0
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class ScoredChunk(BaseModel):
    """A retrieved chunk paired with its cosine similarity score and 1-based rank."""

    chunk: DocumentChunk
    score: float
    rank: int


class RetrievalFeatures(BaseModel):
    """RAG-aware retrieval quality signals extracted prior to LLM routing.

    Designed to separate:
    - high-confidence single-doc lookups (high top1_score, large score_gap_1_2, low doc_dispersion)
    - ambiguous or out-of-domain queries (low top1_score, low mean_topk_score)
    - multi-document synthesis queries (high unique_doc_count / doc_dispersion, flat score_entropy)
    """

    top_k: int
    retrieved_count: int
    top1_score: float
    min_topk_score: float
    mean_topk_score: float
    std_topk_score: float
    score_gap_1_2: float
    score_gap_1_k: float
    score_entropy: float
    unique_doc_count: int
    doc_dispersion: float
    doc_entropy: float
    query_char_len: int
    query_word_count: int
    context_token_estimate: int

    def to_feature_dict(self) -> dict[str, float]:
        """Flat numeric dictionary ready for tabular ML routers (Week 2 Router v3)."""
        return {
            "top1_score": float(self.top1_score),
            "min_topk_score": float(self.min_topk_score),
            "mean_topk_score": float(self.mean_topk_score),
            "std_topk_score": float(self.std_topk_score),
            "score_gap_1_2": float(self.score_gap_1_2),
            "score_gap_1_k": float(self.score_gap_1_k),
            "score_entropy": float(self.score_entropy),
            "unique_doc_count": float(self.unique_doc_count),
            "doc_dispersion": float(self.doc_dispersion),
            "doc_entropy": float(self.doc_entropy),
            "query_char_len": float(self.query_char_len),
            "query_word_count": float(self.query_word_count),
            "context_token_estimate": float(self.context_token_estimate),
        }


class RetrievalResult(BaseModel):
    """Output of the RAG retrieval stage: top-k chunks + RAG-aware routing features."""

    query: str
    chunks: list[ScoredChunk]
    features: RetrievalFeatures
    latency_ms: float


class GenerationResult(BaseModel):
    """Unified output of TieredGateway.generate(prompt, tier=...)."""

    request_id: str = Field(default_factory=lambda: uuid4().hex[:12])
    tier: ModelTier
    model: str
    text: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_cost_usd: float
    completion_cost_usd: float
    total_cost_usd: float
    latency_ms: float
    dry_run: bool = False
    cost_source: str = "tier_table"
    finish_reason: str | None = None


class CostRecord(BaseModel):
    """Persisted JSONL telemetry record for every LLM invocation."""

    timestamp_utc: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
    )
    request_id: str
    router_name: str = "manual"
    query: str = ""
    tier: ModelTier
    model: str
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int
    prompt_cost_usd: float
    completion_cost_usd: float
    total_cost_usd: float
    llm_latency_ms: float
    rag_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    dry_run: bool = False
    cost_source: str = "tier_table"
    cascade_step: int = 0  # Above 0 when this call retried an answer from a cheaper tier
    retrieval_features: RetrievalFeatures | None = None
