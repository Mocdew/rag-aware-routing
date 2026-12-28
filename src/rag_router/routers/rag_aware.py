"""Router v3: query signals combined with the 13 retrieval features."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from rag_router.routers.artifacts import load_artifact, save_artifact
from rag_router.routers.base import RoutingDecision
from rag_router.routers.query_ml import QueryMLRouter
from rag_router.routers.rules import lexical_features
from rag_router.routers.training import (
    DEFAULT_COST_WEIGHT,
    SEED,
    TIERS,
    CVMetrics,
    TrainingExample,
    cv_folds,
    cv_metrics,
    decide,
    fit_classifier,
    labels_of,
    out_of_fold_proba,
    predict_tier_proba,
    require_enough,
)
from rag_router.schemas import RetrievalFeatures

V2_FEATURES = ("v2_p_cheap", "v2_p_mid", "v2_p_top")
LEXICAL_FEATURES = tuple(lexical_features("probe"))
SCORE_FEATURES = (
    "top1_score",
    "min_topk_score",
    "mean_topk_score",
    "std_topk_score",
    "score_gap_1_2",
    "score_gap_1_k",
    "score_entropy",
)
DISPERSION_FEATURES = ("unique_doc_count", "doc_dispersion", "doc_entropy")
SCALE_FEATURES = ("query_char_len", "query_word_count", "context_token_estimate")
RETRIEVAL_FEATURES = (*SCORE_FEATURES, *DISPERSION_FEATURES, *SCALE_FEATURES)
QUERY_FEATURES = (*V2_FEATURES, *LEXICAL_FEATURES)
ALL_FEATURES = (*QUERY_FEATURES, *RETRIEVAL_FEATURES)

# Query length belongs to the query, so "query only" includes it; what is left is pure retrieval
_QUERY_ONLY = (*QUERY_FEATURES, "query_char_len", "query_word_count")
ABLATIONS: dict[str, tuple[str, ...]] = {
    "query only": _QUERY_ONLY,
    "query + scores": (*_QUERY_ONLY, *SCORE_FEATURES),
    "query + dispersion": (*_QUERY_ONLY, *DISPERSION_FEATURES),
    "retrieval only": (*SCORE_FEATURES, *DISPERSION_FEATURES, "context_token_estimate"),
    "all features": ALL_FEATURES,
}

MODEL_FACTORIES: dict[str, Callable[[], Any]] = {
    "logistic_regression": lambda: make_pipeline(
        StandardScaler(), LogisticRegression(C=0.3, max_iter=5000, random_state=SEED)
    ),
    "random_forest": lambda: RandomForestClassifier(
        n_estimators=300, min_samples_leaf=5, random_state=SEED
    ),
    "hist_gradient_boosting": lambda: HistGradientBoostingClassifier(
        max_iter=80, learning_rate=0.05, max_leaf_nodes=7, min_samples_leaf=10, random_state=SEED
    ),
}


def feature_matrix(
    queries: list[str], retrieval: list[RetrievalFeatures], v2_proba: np.ndarray
) -> np.ndarray:
    """Rows in ALL_FEATURES order."""
    rows = []
    for query, features, proba in zip(queries, retrieval, v2_proba, strict=True):
        lexical, signals = lexical_features(query), features.to_feature_dict()
        rows.append(
            [
                *proba,
                *(lexical[name] for name in LEXICAL_FEATURES),
                *(signals[name] for name in RETRIEVAL_FEATURES),
            ]
        )
    return np.array(rows, dtype=float)


def _columns(names: tuple[str, ...]) -> list[int]:
    return [ALL_FEATURES.index(name) for name in names]


def permutation_importance(
    make_model: Callable[[], Any], x: np.ndarray, examples: list[TrainingExample], repeats: int = 10
) -> dict[str, float]:
    """Mean increase in held-out log loss when one feature is shuffled within each CV fold."""
    y = labels_of(examples)
    all_ranks = [t.rank for t in TIERS]
    rng = np.random.default_rng(SEED)
    increases = np.zeros(x.shape[1])
    for train_idx, valid_idx in cv_folds(examples):
        model = fit_classifier(make_model, x[train_idx], y[train_idx])
        x_valid, y_valid = x[valid_idx], y[valid_idx]
        base = log_loss(y_valid, predict_tier_proba(model, x_valid), labels=all_ranks)
        # Score every shuffled copy in one batch; one predict call per copy would be slow
        copies = np.tile(x_valid, (x.shape[1] * repeats, 1))
        n = len(valid_idx)
        for copy in range(x.shape[1] * repeats):
            rows = slice(copy * n, (copy + 1) * n)
            copies[rows, copy // repeats] = rng.permutation(x_valid[:, copy // repeats])
        proba = predict_tier_proba(model, copies).reshape(x.shape[1], repeats, n, len(TIERS))
        for col in range(x.shape[1]):
            losses = [log_loss(y_valid, proba[col, r], labels=all_ranks) for r in range(repeats)]
            increases[col] += (np.mean(losses) - base) * n / len(y)
    ranked = sorted(zip(ALL_FEATURES, increases, strict=True), key=lambda kv: -kv[1])
    return {name: round(float(value), 5) for name, value in ranked}


class RAGAwareRouter:
    """Stacks v2's probabilities with lexical and retrieval-quality signals."""

    ARTIFACT = "router_v3_rag_aware"

    def __init__(
        self,
        model: Any,
        query_router: QueryMLRouter,
        threshold: float,
        metadata: dict | None = None,
    ) -> None:
        self.model = model
        self.query_router = query_router
        self.threshold = threshold
        self.metadata = metadata or {}

    @property
    def name(self) -> str:
        return "router-v3-rag-aware"

    @classmethod
    def train(
        cls,
        examples: list[TrainingExample],
        *,
        query_router: QueryMLRouter,
        v2_oof_proba: np.ndarray,
        cost_weight: float = DEFAULT_COST_WEIGHT,
        diagnostics: bool = True,
    ) -> tuple[RAGAwareRouter, CVMetrics]:
        """Choose the model family by CV log loss, then run the ablation with that family.

        `diagnostics=False` skips the ablation and feature importance, which do not affect routing.
        """
        require_enough(examples)
        x = feature_matrix(
            [ex.query for ex in examples], [ex.features for ex in examples], v2_oof_proba
        )
        family_metrics = {
            name: cv_metrics(out_of_fold_proba(make, x, examples), examples, cost_weight)
            for name, make in MODEL_FACTORIES.items()
        }
        best = min(family_metrics, key=lambda name: family_metrics[name].log_loss)
        make_model = MODEL_FACTORIES[best]
        metrics = family_metrics[best]
        ablation = {
            label: cv_metrics(
                out_of_fold_proba(make_model, x[:, _columns(names)], examples),
                examples,
                cost_weight,
            )
            for label, names in (ABLATIONS.items() if diagnostics else ())
        }
        metadata = {
            "model_family": best,
            "threshold": metrics.threshold,
            "cost_weight": cost_weight,
            "training_examples": len(examples),
            "cv": metrics.__dict__,
            "cv_by_family": {k: v.__dict__ for k, v in family_metrics.items()},
            "ablation": {k: v.__dict__ for k, v in ablation.items()},
            "permutation_importance": (
                permutation_importance(make_model, x, examples) if diagnostics else {}
            ),
        }
        model = fit_classifier(make_model, x, labels_of(examples))
        return cls(model, query_router, metrics.threshold, metadata), metrics

    def route(
        self, query: str, retrieval_features: RetrievalFeatures | None = None
    ) -> RoutingDecision:
        if retrieval_features is None:
            decision = self.query_router.route(query)
            reason = f"No retrieval features; used v2. {decision.reason}"
            return decision.model_copy(update={"reason": reason})
        x = feature_matrix([query], [retrieval_features], self.query_router.predict_proba([query]))
        proba = predict_tier_proba(self.model, x)
        rank = int(decide(proba, self.threshold)[0])
        confidence = min(1.0, float(proba[0, : rank + 1].sum()))
        return RoutingDecision(
            tier=TIERS[rank],
            reason=(
                f"Query + retrieval: P(sufficient)={confidence:.2f} "
                f"(threshold {self.threshold:.2f}), top1={retrieval_features.top1_score:.3f}, "
                f"unique_docs={retrieval_features.unique_doc_count}."
            ),
            confidence=confidence,
        )

    def save(self, directory: Path) -> Path:
        state = {"model": self.model, "threshold": self.threshold}
        self.query_router.save(directory)
        return save_artifact(directory, self.ARTIFACT, state, self.metadata)

    @classmethod
    def load(cls, directory: Path) -> RAGAwareRouter:
        state, metadata = load_artifact(directory, cls.ARTIFACT)
        return cls(state["model"], QueryMLRouter.load(directory), state["threshold"], metadata)
