"""Router v2: a linear classifier over the query text only."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline, make_pipeline, make_union
from sklearn.preprocessing import FunctionTransformer, StandardScaler

from rag_router.routers.artifacts import load_artifact, save_artifact
from rag_router.routers.base import RoutingDecision
from rag_router.routers.rules import lexical_features
from rag_router.routers.training import (
    DEFAULT_COST_WEIGHT,
    SEED,
    TIERS,
    CVMetrics,
    TrainingExample,
    cv_metrics,
    decide,
    fit_classifier,
    labels_of,
    out_of_fold_proba,
    predict_tier_proba,
    require_enough,
)
from rag_router.schemas import RetrievalFeatures

C_GRID = (0.1, 0.3, 1.0, 3.0)


def lexical_matrix(queries: list[str]) -> np.ndarray:
    return np.array([list(lexical_features(q).values()) for q in queries])


def make_query_model(c: float) -> Pipeline:
    return make_pipeline(
        make_union(
            TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True),
            TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True),
            make_pipeline(FunctionTransformer(lexical_matrix), StandardScaler()),
        ),
        LogisticRegression(C=c, max_iter=5000, random_state=SEED),
    )


class QueryMLRouter:
    """TF-IDF plus length and syntax signals -> logistic regression over oracle tiers."""

    ARTIFACT = "router_v2_query_ml"

    def __init__(self, model: Any, threshold: float, metadata: dict | None = None) -> None:
        self.model = model
        self.threshold = threshold
        self.metadata = metadata or {}

    @property
    def name(self) -> str:
        return "router-v2-query-ml"

    @classmethod
    def train(
        cls, examples: list[TrainingExample], *, cost_weight: float = DEFAULT_COST_WEIGHT
    ) -> tuple[QueryMLRouter, np.ndarray, CVMetrics]:
        """Fit on all examples; also return the out-of-fold probabilities that v3 stacks on."""
        require_enough(examples)
        queries = [ex.query for ex in examples]
        candidates = {
            c: out_of_fold_proba(lambda c=c: make_query_model(c), queries, examples)
            for c in C_GRID
        }
        scored = {c: cv_metrics(p, examples, cost_weight) for c, p in candidates.items()}
        best = min(scored, key=lambda c: (scored[c].log_loss, c))
        model = fit_classifier(lambda: make_query_model(best), queries, labels_of(examples))
        metrics = scored[best]
        metadata = {
            "threshold": metrics.threshold,
            "cost_weight": cost_weight,
            "regularization_c": best,
            "training_examples": len(examples),
            "cv": metrics.__dict__,
        }
        return cls(model, metrics.threshold, metadata), candidates[best], metrics

    def predict_proba(self, queries: list[str]) -> np.ndarray:
        return predict_tier_proba(self.model, queries)

    def route(
        self, query: str, retrieval_features: RetrievalFeatures | None = None
    ) -> RoutingDecision:
        proba = self.predict_proba([query])
        rank = int(decide(proba, self.threshold)[0])
        confidence = min(1.0, float(proba[0, : rank + 1].sum()))
        return RoutingDecision(
            tier=TIERS[rank],
            reason=(
                f"Query text only: P(sufficient)={confidence:.2f} "
                f"(threshold {self.threshold:.2f})."
            ),
            confidence=confidence,
        )

    def save(self, directory: Path) -> Path:
        state = {"model": self.model, "threshold": self.threshold}
        return save_artifact(directory, self.ARTIFACT, state, self.metadata)

    @classmethod
    def load(cls, directory: Path) -> QueryMLRouter:
        state, metadata = load_artifact(directory, cls.ARTIFACT)
        return cls(state["model"], state["threshold"], metadata)
