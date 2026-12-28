"""Does a router beat the simple choices? The decision rule for the v2 run.

The rule was fixed on 28 December 2026, before any v2 question was labeled. Changing it after
seeing v2 results would defeat its purpose.

Net gain is the difference in `routing_utility`: extra pass rate, plus `cost_weight` times the cost
saved as a share of always using the top tier. A router counts as better than a baseline when its
net gain is at least `MIN_NET_GAIN` and the 95% interval is above zero. It has to beat both
baselines, always cheap and always mid, when all questions from both splits are labeled.

Questions are scored by cross-validation (`frontier.cross_validated_ranks`): each one is routed by
routers trained and tuned without its group, and its results are averaged over several random fold
assignments, because a single one can move the net gain by more than `MIN_NET_GAIN`. This judges the training method, not one saved router.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

import numpy as np
from pydantic import BaseModel

from rag_router.eval.policies import bootstrap_interval, bootstrap_resamples

MIN_NET_GAIN = 0.02
# Two-sided 5% test with 80% power: 1.96 + 0.84 standard errors
POWER_FACTOR = 2.8

Reading = Literal["better", "too small", "unclear", "worse"]


class BaselineComparison(BaseModel):
    """`candidate` minus `baseline` on the same questions, with a 95% interval on the net gain."""

    candidate: str
    baseline: str
    pass_rate_diff: float
    cost_diff_vs_top: float  # Share of always-top cost; negative means the candidate is cheaper
    net_gain: float
    net_gain_ci: tuple[float, float]
    # Smallest true gain all the questions would find 80% of the time; None without any variation
    detectable_gain: float | None
    reading: Reading


def read_gain(net_gain: float, interval: tuple[float, float]) -> Reading:
    low, high = interval
    if high < 0:
        return "worse"
    if low <= 0:
        return "unclear"
    return "better" if net_gain >= MIN_NET_GAIN else "too small"


def compare_to_baseline(
    *,
    candidate: str,
    baseline: str,
    pass_diff: np.ndarray,
    cost_diff: np.ndarray,
    top_cost: np.ndarray,
    groups: Sequence[str],
    cost_weight: float,
    total: int,
) -> BaselineComparison:
    """Compare per-question results. Whole groups are resampled, because questions about the same
    passage tend to pass or fail together."""
    names, member = np.unique(np.asarray(groups), return_inverse=True)

    def by_group(values: np.ndarray) -> np.ndarray:
        return np.bincount(member, weights=values, minlength=len(names))

    size, passes = by_group(np.ones(len(member))), by_group(pass_diff)
    cost, top = by_group(cost_diff), by_group(top_cost)

    def gain(idx: np.ndarray) -> np.ndarray:
        spent, reference = cost[idx].sum(axis=-1), top[idx].sum(axis=-1)
        share = np.divide(spent, reference, out=np.zeros_like(spent), where=reference > 0)
        return passes[idx].sum(axis=-1) / size[idx].sum(axis=-1) - cost_weight * share

    samples = gain(bootstrap_resamples(len(names)))
    net_gain = round(float(gain(np.arange(len(names))[None, :])[0]), 4)
    interval = bootstrap_interval(samples)
    # Standard error, scaled from the questions seen to the full split
    error = float(samples.std() * np.sqrt(len(member) / total))
    top_total = float(top_cost.sum())
    return BaselineComparison(
        candidate=candidate,
        baseline=baseline,
        pass_rate_diff=round(float(pass_diff.mean()), 4),
        cost_diff_vs_top=round(float(cost_diff.sum()) / top_total, 4) if top_total else 0.0,
        net_gain=net_gain,
        net_gain_ci=interval,
        detectable_gain=round(POWER_FACTOR * error, 4) if error > 1e-9 else None,
        reading=read_gain(net_gain, interval),
    )


def beats_both(comparisons: list[BaselineComparison]) -> list[str]:
    """Candidates that are better than every baseline they were compared with."""
    candidates = dict.fromkeys(c.candidate for c in comparisons)
    return [
        name
        for name in candidates
        if all(c.reading == "better" for c in comparisons if c.candidate == name)
    ]
