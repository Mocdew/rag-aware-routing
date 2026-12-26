"""Answer with the cheapest tier first and escalate while the answer check is not confident."""

from __future__ import annotations

from rag_router.cascade.checker import check_answer
from rag_router.cascade.schemas import CascadeResult, CascadeStep
from rag_router.gateway import TieredGateway
from rag_router.rag.prompts import RAG_SYSTEM_PROMPT, format_rag_prompt
from rag_router.schemas import ModelTier, RetrievalResult

CASCADE_NAME = "cascade"
DEFAULT_CASCADE_THRESHOLD = 0.7


def run_cascade(
    gateway: TieredGateway,
    query: str,
    retrieval: RetrievalResult,
    *,
    threshold: float = DEFAULT_CASCADE_THRESHOLD,
) -> CascadeResult:
    """Keep the first answer whose confidence reaches `threshold`; the top tier is always kept.

    If a stronger tier fails, for example on a used-up quota, the last answer is returned and
    `interrupted_by` names the error.
    """
    prompt = format_rag_prompt(query, retrieval.chunks)
    steps: list[CascadeStep] = []
    tier: ModelTier | None = ModelTier.CHEAP
    while tier is not None:
        try:
            generation = gateway.generate(
                prompt,
                tier=tier,
                system_prompt=RAG_SYSTEM_PROMPT,
                query_for_log=query,
                router_name=CASCADE_NAME,
                rag_latency_ms=0.0 if steps else retrieval.latency_ms,
                cascade_step=len(steps),
                retrieval_features=retrieval.features,
            )
        except Exception as exc:
            if not steps:
                raise
            steps[-1].escalated = False
            return CascadeResult(
                threshold=threshold, steps=steps, interrupted_by=type(exc).__name__
            )
        check = check_answer(query, retrieval.chunks, generation)
        stronger = tier.next_tier() if check.confidence < threshold else None
        steps.append(
            CascadeStep(
                tier=tier, generation=generation, check=check, escalated=stronger is not None
            )
        )
        tier = stronger
    return CascadeResult(threshold=threshold, steps=steps)
