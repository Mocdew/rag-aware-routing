"""Shared training utilities for the learned routers (v2 and v3).

Both routers predict the oracle tier and then use the same decision rule: pick the cheapest tier
whose estimated probability of being sufficient, P(oracle tier <= t), reaches a threshold. The
threshold is tuned on out-of-fold training predictions, never on the test split.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.dummy import DummyClassifier
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import StratifiedGroupKFold

from rag_router.schemas import ModelTier, RetrievalFeatures

TIERS = sorted(ModelTier, key=lambda t: t.rank)
MIN_TRAINING_EXAMPLES = 12
DEFAULT_COST_WEIGHT = 0.3
THRESHOLD_GRID = tuple(round(x, 2) for x in np.arange(0.30, 0.96, 0.05))
SEED = 13


@dataclass(frozen=True)
class TrainingExample:
    """One labeled query, including replayable per-tier results for threshold tuning."""

    query: str
    features: RetrievalFeatures
    oracle_tier: ModelTier
    group_id: str
    passed: tuple[bool, bool, bool]
    cost_usd: tuple[float, float, float]


@dataclass(frozen=True)
class CVMetrics:
    log_loss: float
    macro_f1: float
    accuracy: float
    utility: float
    threshold: float


def labels_of(examples: list[TrainingExample]) -> np.ndarray:
    return np.array([ex.oracle_tier.rank for ex in examples])


def fit_classifier(make_model: Callable[[], Any], x: Any, y: np.ndarray) -> Any:
    """Fit a model, falling back to a constant one when only a single tier is present."""
    model = make_model() if len(np.unique(y)) > 1 else DummyClassifier(strategy="prior")
    with warnings.catch_warnings():
        # scikit-learn 1.10 renames C to alpha, but releases that support Python 3.11 only have C
        warnings.filterwarnings("ignore", message="'C' was deprecated", category=FutureWarning)
        return model.fit(x, y)


def predict_tier_proba(model: Any, x: Any) -> np.ndarray:
    """Class probabilities in a fixed cheap/mid/top layout, even if a tier was never seen."""
    raw = model.predict_proba(x)
    full = np.zeros((raw.shape[0], len(TIERS)))
    full[:, np.asarray(model.classes_, dtype=int)] = raw
    return full


def cv_folds(
    examples: list[TrainingExample], seed: int = SEED
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Grouped folds, so queries about the same passage never sit on both sides."""
    y = labels_of(examples)
    groups = [ex.group_id for ex in examples]
    n_splits = min(5, len(set(groups)))
    splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    with warnings.catch_warnings():
        # Rare tiers can have fewer members than folds; that is expected on partial label sets
        warnings.filterwarnings("ignore", message="The least populated class")
        return [
            (tr, va) for tr, va in splitter.split(np.zeros(len(y)), y, groups) if len(va)
        ]


def out_of_fold_proba(
    make_model: Callable[[], Any], x: Any, examples: list[TrainingExample]
) -> np.ndarray:
    y = labels_of(examples)
    proba = np.zeros((len(examples), len(TIERS)))
    for train_idx, valid_idx in cv_folds(examples):
        if isinstance(x, np.ndarray):
            x_train, x_valid = x[train_idx], x[valid_idx]
        else:
            x_train, x_valid = [x[i] for i in train_idx], [x[i] for i in valid_idx]
        model = fit_classifier(make_model, x_train, y[train_idx])
        proba[valid_idx] = predict_tier_proba(model, x_valid)
    return proba


def decide(proba: np.ndarray, threshold: float) -> np.ndarray:
    """Rank of the cheapest tier whose cumulative sufficiency probability meets `threshold`."""
    sufficient = np.cumsum(proba, axis=1) >= threshold - 1e-9
    sufficient[:, -1] = True
    return sufficient.argmax(axis=1)


def routing_utility(
    chosen: np.ndarray, examples: list[TrainingExample], cost_weight: float
) -> float:
    """Pass rate minus `cost_weight` times cost relative to always using the top tier."""
    rows = np.arange(len(examples))
    passed = np.array([ex.passed for ex in examples], dtype=float)
    cost = np.array([ex.cost_usd for ex in examples])
    top_cost = cost[:, -1].sum()
    relative_cost = cost[rows, chosen].sum() / top_cost if top_cost > 0 else 0.0
    return float(passed[rows, chosen].mean() - cost_weight * relative_cost)


def tune_threshold(
    proba: np.ndarray, examples: list[TrainingExample], cost_weight: float
) -> float:
    return max(
        THRESHOLD_GRID,
        key=lambda t: (round(routing_utility(decide(proba, t), examples, cost_weight), 6), -t),
    )


def cv_metrics(
    proba: np.ndarray, examples: list[TrainingExample], cost_weight: float
) -> CVMetrics:
    y = labels_of(examples)
    threshold = tune_threshold(proba, examples, cost_weight)
    chosen = decide(proba, threshold)
    return CVMetrics(
        log_loss=round(float(log_loss(y, proba, labels=[t.rank for t in TIERS])), 4),
        macro_f1=round(float(f1_score(y, chosen, average="macro", zero_division=0)), 4),
        accuracy=round(float((y == chosen).mean()), 4),
        utility=round(routing_utility(chosen, examples, cost_weight), 4),
        threshold=float(threshold),
    )


def require_enough(examples: list[TrainingExample]) -> None:
    groups = len({ex.group_id for ex in examples})
    if len(examples) < MIN_TRAINING_EXAMPLES or groups < 2:
        raise ValueError(
            f"Need at least {MIN_TRAINING_EXAMPLES} labeled training queries from 2 or more "
            f"groups, got {len(examples)}. Run `rag-router label` first."
        )
