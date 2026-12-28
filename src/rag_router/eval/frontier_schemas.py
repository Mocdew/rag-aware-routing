"""Shape of `frontier.json`, read by the website (web/src/data/frontier.ts)."""

from __future__ import annotations

from pydantic import BaseModel

from rag_router.eval.comparison import BaselineComparison
from rag_router.schemas import ModelTier


class FrontierPoint(BaseModel):
    """One strategy at one threshold, scored on the held-out split."""

    strategy: str  # "fixed", "router-v1-rules", "router-v2-query-ml", "router-v3-rag-aware", "cascade"
    label: str  # Human-readable, e.g. "Always cheap" or "Cascade @ 0.70"
    threshold: float | None  # None for strategies without one
    tuned: bool  # The threshold was chosen on the training split
    pass_rate: float
    pass_rate_ci: tuple[float, float]
    avg_quality: float
    cost_per_query_usd: float  # Includes every cascade attempt
    savings_vs_top_pct: float  # Negative when dearer than always using the top tier
    avg_latency_ms: float  # Sum over cascade attempts
    avg_calls: float  # 1.0 except for the cascade
    tier_share: dict[ModelTier, float]  # Tier that gave the final answer
    on_frontier: bool  # Not dominated by another tuned or fixed point; sweeps are False


class FrontierReport(BaseModel):
    dry_run: bool
    test_queries_labeled: int
    test_queries_total: int
    train_queries_labeled: int
    queries_total: int  # Both splits, labeled or not
    cost_weight: float
    points: list[FrontierPoint]
    # Strategies against always cheap and mid, cross-validated over both splits
    comparisons: list[BaselineComparison] = []
