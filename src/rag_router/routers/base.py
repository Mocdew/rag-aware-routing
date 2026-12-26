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


COMPLEX_QUERY_KEYWORDS = re.compile(
    r"\b(compare|contrast|interact|trade-?off|synthesize|across|multi-region|jurisdiction|versus|vs\.?)\b",
    re.IGNORECASE,
)


class QueryOnlyRouter:
    """Retrieval-blind baseline router that inspects surface query text only.

    Illustrates why query-only routers under-route concise multi-hop or weak-grounding
    questions that look simple on the surface.
    """

    @property
    def name(self) -> str:
        return "query-only-rules"

    def route(
        self,
        query: str,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> RoutingDecision:
        words = query.strip().split()
        word_count = len(words)
        has_complex_kw = bool(COMPLEX_QUERY_KEYWORDS.search(query))

        if GREETING_PATTERN.match(query) or word_count <= 3:
            return RoutingDecision(
                tier=ModelTier.CHEAP,
                reason="Greeting or ultra-short prompt routed to cheap tier (retrieval ignored).",
            )

        if word_count >= 26 or (word_count >= 18 and has_complex_kw):
            return RoutingDecision(
                tier=ModelTier.TOP,
                reason=(
                    f"Long/multi-clause prompt ({word_count} words, synthesis keyword={has_complex_kw}) "
                    "-> top tier (retrieval ignored)."
                ),
            )

        if word_count >= 15 or has_complex_kw:
            return RoutingDecision(
                tier=ModelTier.MID,
                reason=(
                    f"Moderate prompt length/keywords ({word_count} words) "
                    "-> mid tier (retrieval ignored)."
                ),
            )

        return RoutingDecision(
            tier=ModelTier.CHEAP,
            reason=(
                f"Short surface query ({word_count} words, no complex keywords) "
                "-> cheap tier without checking retrieval dispersion or grounding."
            ),
        )


# TF-IDF cosine scores are far lower than dense ones and always spread across several docs, so
# the dense rules send everything to TOP. The top-1/top-2 margin is what separates lookups.
TFIDF_MIN_TOP1 = 0.15
TFIDF_LOOKUP_GAP = 0.09


class HeuristicRAGPreviewRouter:
    """Hand-written rules over the retrieval features; the learned counterpart is Router v3.

    Escalation logic:
    1. Greetings / trivial conversational turns -> CHEAP.
    2. Very low top-1 similarity (weak retrieval grounding) -> TOP.
    3. High document dispersion + multi-clause/long query (multi-doc synthesis) -> TOP.
    4. Sharp top-1 match concentrated in 1-2 docs -> CHEAP; moderate spread -> MID.

    The "tfidf" backend uses its own cutoffs (see `_route_tfidf`).
    """

    def __init__(self, embedding_backend: str = "fastembed") -> None:
        self.embedding_backend = embedding_backend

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
        if self.embedding_backend == "tfidf":
            return self._route_tfidf(f)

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

    @staticmethod
    def _route_tfidf(f: RetrievalFeatures) -> RoutingDecision:
        if f.top1_score < TFIDF_MIN_TOP1:
            return RoutingDecision(
                tier=ModelTier.TOP,
                reason=(
                    f"Low top-1 retrieval similarity ({f.top1_score:.3f} < {TFIDF_MIN_TOP1}) "
                    "indicates weak grounding; escalating to top tier."
                ),
            )
        if f.score_gap_1_2 >= TFIDF_LOOKUP_GAP:
            return RoutingDecision(
                tier=ModelTier.CHEAP,
                reason=(
                    f"One clear best match (top1={f.top1_score:.3f}, "
                    f"gap_1_2={f.score_gap_1_2:.3f} >= {TFIDF_LOOKUP_GAP}) -> cheap tier."
                ),
            )
        if f.unique_doc_count >= 3 and f.query_word_count >= 12:
            return RoutingDecision(
                tier=ModelTier.TOP,
                reason=(
                    f"Multi-document synthesis signal (unique_docs={f.unique_doc_count}, "
                    f"gap_1_2={f.score_gap_1_2:.3f}, {f.query_word_count} words) -> top tier."
                ),
            )
        return RoutingDecision(
            tier=ModelTier.MID,
            reason=(
                f"No clear best match (top1={f.top1_score:.3f}, "
                f"gap_1_2={f.score_gap_1_2:.3f}) -> mid tier."
            ),
        )
