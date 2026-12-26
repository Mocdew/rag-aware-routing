"""Routing strategies offered by the HTTP API, with lazy loading of the trained models."""

from __future__ import annotations

import logging
from pathlib import Path
from threading import Lock
from typing import Literal, get_args

from pydantic import BaseModel

from rag_router.routers import (
    BaseRouter,
    FixedTierRouter,
    HeuristicRAGPreviewRouter,
    QueryMLRouter,
    QueryOnlyRouter,
    RAGAwareRouter,
    RuleBasedRouter,
)
from rag_router.schemas import ModelTier

logger = logging.getLogger(__name__)

StrategyId = Literal["rag-heuristic", "query-only", "fixed", "v1", "v2", "v3", "cascade"]
STRATEGY_IDS: tuple[StrategyId, ...] = get_args(StrategyId)

DESCRIPTIONS: dict[StrategyId, str] = {
    "rag-heuristic": "Hand-written rules over the retrieval signals.",
    "query-only": "Hand-written rules that ignore retrieval; a simple baseline.",
    "fixed": "Always the tier given in `tier`.",
    "v1": "Benchmarked rules over the question text.",
    "v2": "Trained classifier over the question text.",
    "v3": "Trained classifier over the question text and the retrieval signals.",
    "cascade": "Answers with cheap, checks the answer, and moves up a tier below the threshold.",
}

# Retrieval setup of the benchmark index that v3 learned its score ranges from
V3_TRAINED_BACKEND = "fastembed"
V3_TRAINED_TOP_K = 8


class StrategyUnavailableError(RuntimeError):
    """A trained router can't be loaded on this deployment."""


class StrategyInfo(BaseModel):
    id: StrategyId
    description: str
    available: bool
    unavailable_reason: str | None = None


class StrategyRegistry:
    """Builds routers by id and keeps each trained model in memory after its first use."""

    def __init__(self, models_dir: Path, embedding_backend: str) -> None:
        self._models_dir = models_dir
        self._embedding_backend = embedding_backend
        self._trained: dict[str, BaseRouter] = {}
        self._lock = Lock()

    def get(self, strategy: StrategyId, tier: ModelTier = ModelTier.CHEAP) -> BaseRouter | None:
        """Return the router, or None for the cascade, which picks its tier after answering."""
        if strategy == "cascade":
            return None
        if strategy == "fixed":
            return FixedTierRouter(tier)
        if strategy == "rag-heuristic":
            return HeuristicRAGPreviewRouter(self._embedding_backend)
        if strategy == "query-only":
            return QueryOnlyRouter()
        if strategy == "v1":
            return RuleBasedRouter()
        return self._load_trained(strategy)

    def _load_trained(self, strategy: StrategyId) -> BaseRouter:
        with self._lock:
            if strategy not in self._trained:
                loader = QueryMLRouter if strategy == "v2" else RAGAwareRouter
                try:
                    self._trained[strategy] = loader.load(self._models_dir)
                except Exception as exc:  # A bad model file can raise almost anything
                    logger.warning("Router %s could not be loaded", strategy, exc_info=True)
                    raise StrategyUnavailableError(
                        f"Router {strategy} is not available on this server: "
                        f"{_load_failure(exc)} Other routers still work; see /api/routers."
                    ) from exc
            return self._trained[strategy]

    def describe(self) -> list[StrategyInfo]:
        infos = []
        for strategy in STRATEGY_IDS:
            reason = None
            try:
                self.get(strategy)
            except StrategyUnavailableError as exc:
                reason = str(exc)
            infos.append(
                StrategyInfo(
                    id=strategy,
                    description=DESCRIPTIONS[strategy],
                    available=reason is None,
                    unavailable_reason=reason,
                )
            )
        return infos

    def warnings(self, strategy: StrategyId, top_k: int) -> list[str]:
        """Say when v3 sees retrieval scores unlike the ones it was trained on."""
        if strategy != "v3":
            return []
        if (self._embedding_backend, top_k) == (V3_TRAINED_BACKEND, V3_TRAINED_TOP_K):
            return []
        message = (
            f"Router v3 was trained on {V3_TRAINED_BACKEND} scores with top_k={V3_TRAINED_TOP_K}, "
            f"but this request used {self._embedding_backend} with top_k={top_k}. "
            "Its choice may be less reliable, and the benchmark results don't apply."
        )
        return [message]


def _load_failure(exc: Exception) -> str:
    if isinstance(exc, FileNotFoundError):
        return "its trained model file is missing."
    if isinstance(exc, RuntimeError):
        return "it was trained with a different scikit-learn version."
    return "its trained model file could not be read."
