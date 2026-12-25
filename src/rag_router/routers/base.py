"""Router protocol, fixed-tier baselines, and RAG-aware heuristic preview router."""

from __future__ import annotations

import re
from typing import Protocol

from pydantic import BaseModel

from rag_router.schemas import ModelTier, RetrievalFeatures

GREETING_PATTERN = re.compile(
    r"^\s*(hi|hello|hey|good\s+(morning|afternoon|evening)|thanks|thank\s+you)\b[!?. ]*$",
    re.IGNORECASE,
)


class RoutingDecision(BaseModel):
    """Output of a router before an LLM tier is invoked."""

    tier: ModelTier
    reason: str
    confidence: float = 1.0


class BaseRouter(Protocol):
    """Common interface for fixed baselines, rule routers, ML classifiers, and RAG routers."""

    @property
    def name(self) -> str: ...

    def route(
        self,
        query: str,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> RoutingDecision: ...


class FixedTierRouter:
    """Baseline router that pins every request to a chosen tier (always-cheap / mid / top)."""

    def __init__(self, tier: ModelTier) -> None:
        self.tier = tier

    @property
    def name(self) -> str:
        return f"always-{self.tier.value}"

    def route(
        self,
        query: str,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> RoutingDecision:
        return RoutingDecision(
            tier=self.tier,
            reason=f"Pinned to fixed tier '{self.tier.value}'.",
            confidence=1.0,
        )


class HeuristicRAGPreviewRouter:
    """Preview rule + RAG-feature router foreshadowing Week 2's learned Router v3.

    Escalation logic:
    1. Greetings / trivial conversational turns -> CHEAP.
    2. Very low top-1 similarity (weak retrieval grounding) -> TOP.
    3. High document dispersion + multi-clause/long query (multi-doc synthesis) -> TOP.
    4. Sharp top-1 match concentrated in 1-2 docs -> CHEAP; moderate spread -> MID.
    """

    @property
    def name(self) -> str:
        return "rag-heuristic-preview"

    def route(
        self,
        query: str,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> RoutingDecision:
        if GREETING_PATTERN.match(query) or len(query.strip().split()) <= 3:
            return RoutingDecision(
                tier=ModelTier.CHEAP,
                reason="Greeting or ultra-short query routed to cheap tier.",
            )

        if retrieval_features is None or retrieval_features.retrieved_count == 0:
            return RoutingDecision(
                tier=ModelTier.MID,
                reason="No retrieval features available; defaulting to mid tier.",
            )

        f = retrieval_features

        # Low retrieval similarity: model must reason carefully / abstain cleanly
        if f.top1_score < 0.35:
            return RoutingDecision(
                tier=ModelTier.TOP,
                reason=(
                    f"Low top-1 retrieval similarity ({f.top1_score:.3f} < 0.35) "
                    "indicates weak grounding; escalating to top tier."
                ),
            )

        # Multi-document synthesis: evidence spread across >=4 distinct docs or high doc entropy
        if (f.unique_doc_count >= 4 and f.query_word_count >= 12) or (
            f.doc_dispersion >= 0.8 and f.score_gap_1_2 < 0.05
        ):
            return RoutingDecision(
                tier=ModelTier.TOP,
                reason=(
                    f"Multi-document synthesis signal (unique_docs={f.unique_doc_count}, "
                    f"dispersion={f.doc_dispersion:.2f}, gap_1_2={f.score_gap_1_2:.3f}) -> top tier."
                ),
            )

        # Clean single-doc lookup: concentrated in <=2 docs with solid top-1 or clear margin
        if f.unique_doc_count <= 2 and (f.top1_score >= 0.55 or f.score_gap_1_2 >= 0.06):
            return RoutingDecision(
                tier=ModelTier.CHEAP,
                reason=(
                    f"Focused retrieval ({f.unique_doc_count} docs, top1={f.top1_score:.3f}, "
                    f"gap_1_2={f.score_gap_1_2:.3f}) -> cheap tier."
                ),
            )

        return RoutingDecision(
            tier=ModelTier.MID,
            reason=(
                f"Moderate complexity/dispersion (unique_docs={f.unique_doc_count}, "
                f"top1={f.top1_score:.3f}) -> mid tier."
            ),
        )
