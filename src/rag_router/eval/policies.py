"""Replay routing policies over cached 3-tier outcomes at zero API cost."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from pydantic import BaseModel
from sklearn.metrics import accuracy_score, f1_score

from rag_router.dataset.schemas import BenchmarkItem
from rag_router.labeling.schemas import OracleLabel
from rag_router.routers.base import BaseRouter, FixedTierRouter
from rag_router.routers.training import TrainingExample
from rag_router.schemas import ModelTier

BOOTSTRAP_SAMPLES = 2000
ORACLE_POLICY = "oracle"


@dataclass(frozen=True)
class LabeledQuery:
    item: BenchmarkItem
    label: OracleLabel


class PolicyResult(BaseModel):
    policy: str
    queries: int
    pass_rate: float
    pass_rate_ci: tuple[float, float]
    avg_quality: float
    total_cost_usd: float
    cost_per_query_usd: float
    savings_vs_top_pct: float
    tier_share: dict[ModelTier, float]
    oracle_macro_f1: float
    oracle_accuracy: float


class PairedDifference(BaseModel):
    """`candidate` minus `baseline` on the same queries, with 95% bootstrap intervals."""

    candidate: str
    baseline: str
    pass_rate_diff: float
    pass_rate_ci: tuple[float, float]
    cost_diff_pct: float
    cost_diff_ci: tuple[float, float]

    @property
    def conclusive(self) -> bool:
        """True when either interval excludes zero."""
        return any(
            low > 0 or high < 0 for low, high in (self.pass_rate_ci, self.cost_diff_ci)
        )


def join_labels(items: list[BenchmarkItem], labels: list[OracleLabel]) -> list[LabeledQuery]:
    by_id = {label.query_id: label for label in labels}
    return [LabeledQuery(i, by_id[i.query_id]) for i in items if i.query_id in by_id]


def to_training_examples(rows: list[LabeledQuery]) -> list[TrainingExample]:
    return [
        TrainingExample(
            query=row.item.query,
            features=row.label.features,
            oracle_tier=row.label.oracle_tier,
            group_id=row.item.group_id,
            passed=tuple(row.label.outcomes[t].passed for t in ModelTier),
            cost_usd=tuple(row.label.outcomes[t].cost_usd for t in ModelTier),
        )
        for row in rows
    ]


def bootstrap_interval(samples: np.ndarray) -> tuple[float, float]:
    low, high = np.percentile(samples, [2.5, 97.5])
    return round(float(low), 4), round(float(high), 4)


def bootstrap_resamples(n: int) -> np.ndarray:
    return np.random.default_rng(13).integers(0, n, size=(BOOTSTRAP_SAMPLES, n))


def choose_tiers(
    rows: list[LabeledQuery], routers: list[BaseRouter]
) -> dict[str, list[ModelTier]]:
    """Tier chosen by every policy for every query: baselines, given routers, then the oracle."""
    policies = [*(FixedTierRouter(t) for t in ModelTier), *routers]
    chosen = {
        router.name: [router.route(r.item.query, r.label.features).tier for r in rows]
        for router in policies
    }
    chosen[ORACLE_POLICY] = [r.label.oracle_tier for r in rows]
    return chosen


def evaluate_policy(
    policy: str, rows: list[LabeledQuery], tiers: list[ModelTier]
) -> PolicyResult:
    outcomes = [row.label.outcomes[tier] for row, tier in zip(rows, tiers, strict=True)]
    passed = np.array([o.passed for o in outcomes], dtype=float)
    cost = sum(o.cost_usd for o in outcomes)
    top_cost = sum(row.label.outcomes[ModelTier.TOP].cost_usd for row in rows)
    truth = [row.label.oracle_tier.rank for row in rows]
    predicted = [tier.rank for tier in tiers]
    return PolicyResult(
        policy=policy,
        queries=len(rows),
        pass_rate=round(float(passed.mean()), 4),
        pass_rate_ci=bootstrap_interval(passed[bootstrap_resamples(len(rows))].mean(axis=1)),
        avg_quality=round(float(np.mean([o.quality for o in outcomes])), 4),
        total_cost_usd=cost,
        cost_per_query_usd=cost / len(rows),
        savings_vs_top_pct=round((1 - cost / top_cost) * 100, 2) if top_cost else 0.0,
        tier_share={t: round(tiers.count(t) / len(tiers), 4) for t in ModelTier},
        oracle_macro_f1=round(
            float(f1_score(truth, predicted, average="macro", zero_division=0)), 4
        ),
        oracle_accuracy=round(float(accuracy_score(truth, predicted)), 4),
    )


def compare_policies(
    rows: list[LabeledQuery],
    chosen: dict[str, list[ModelTier]],
    *,
    candidate: str,
    baseline: str,
) -> PairedDifference:
    def column(policy: str, attr: str) -> np.ndarray:
        return np.array(
            [
                float(getattr(row.label.outcomes[tier], attr))
                for row, tier in zip(rows, chosen[policy], strict=True)
            ]
        )

    idx = bootstrap_resamples(len(rows))
    pass_diff = column(candidate, "passed") - column(baseline, "passed")
    cost_new, cost_old = column(candidate, "cost_usd"), column(baseline, "cost_usd")
    cost_ratio = (cost_new[idx].sum(axis=1) / cost_old[idx].sum(axis=1) - 1) * 100
    return PairedDifference(
        candidate=candidate,
        baseline=baseline,
        pass_rate_diff=round(float(pass_diff.mean()), 4),
        pass_rate_ci=bootstrap_interval(pass_diff[idx].mean(axis=1)),
        cost_diff_pct=round(float(cost_new.sum() / cost_old.sum() - 1) * 100, 2),
        cost_diff_ci=bootstrap_interval(cost_ratio),
    )
