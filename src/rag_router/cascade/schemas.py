"""Typed results of the answer checker and the escalation loop."""

from __future__ import annotations

from pydantic import BaseModel, Field

from rag_router.schemas import GenerationResult, ModelTier


class AnswerCheck(BaseModel):
    """How well one answer is supported by the retrieved context, without a reference answer."""

    confidence: float = Field(ge=0.0, le=1.0)
    signals: dict[str, float] = Field(default_factory=dict)
    reason: str


class CascadeStep(BaseModel):
    tier: ModelTier
    generation: GenerationResult
    check: AnswerCheck
    escalated: bool


class CascadeResult(BaseModel):
    """Every attempt in order; the last one is the answer that is returned."""

    threshold: float
    steps: list[CascadeStep] = Field(min_length=1)
    interrupted_by: str | None = None  # Error that stopped escalation, so a weak answer was kept

    @property
    def final(self) -> CascadeStep:
        return self.steps[-1]

    @property
    def total_cost_usd(self) -> float:
        return sum(s.generation.total_cost_usd for s in self.steps)

    @property
    def total_latency_ms(self) -> float:
        return sum(s.generation.latency_ms for s in self.steps)
