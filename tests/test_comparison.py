"""The decision rule for whether a router beats the simple choices."""

from __future__ import annotations

import numpy as np
import pytest
from test_frontier import _row

from rag_router.eval import frontier
from rag_router.eval.comparison import (
    BaselineComparison,
    beats_both,
    compare_to_baseline,
    read_gain,
)
from rag_router.eval.frontier import (
    baseline_verdict,
    compare_with_baselines,
    cross_validated_ranks,
)
from rag_router.eval.frontier_schemas import FrontierReport
from rag_router.eval.policies import LabeledQuery
from rag_router.routers import QueryMLRouter


def _compare(pass_diff: list[float], groups: list[str], **changes: object) -> BaselineComparison:
    n = len(pass_diff)
    values = {
        "candidate": "Router v3",
        "baseline": "Always mid",
        "pass_diff": np.array(pass_diff),
        "cost_diff": np.zeros(n),
        "top_cost": np.ones(n),
        "groups": groups,
        "cost_weight": 0.3,
        "total": n,
    }
    return compare_to_baseline(**{**values, **changes})


def test_reading_needs_a_clear_and_large_enough_gain() -> None:
    assert read_gain(0.05, (0.01, 0.09)) == "better"
    assert read_gain(0.01, (0.005, 0.015)) == "too small"
    assert read_gain(0.05, (0.0, 0.1)) == "unclear"
    assert read_gain(-0.05, (-0.09, -0.01)) == "worse"


def test_net_gain_trades_pass_rate_against_cost() -> None:
    # 10 points fewer passes, but half of always-top cost saved: -0.10 + 0.3 * 0.5
    diff = [-1.0] + [0.0] * 9
    result = _compare(diff, [f"g{i}" for i in range(10)], cost_diff=np.full(10, -0.5))
    assert result.pass_rate_diff == -0.1
    assert result.cost_diff_vs_top == -0.5
    assert result.net_gain == pytest.approx(0.05)


def test_related_questions_count_as_one_piece_of_evidence() -> None:
    diff = [1.0] * 4 + [0.0] * 4 + [1.0] * 4 + [0.0] * 4
    alone = _compare(diff, [f"g{i}" for i in range(16)])
    together = _compare(diff, [f"g{i // 4}" for i in range(16)])
    assert alone.net_gain == together.net_gain == 0.5
    low, high = alone.net_gain_ci
    wide_low, wide_high = together.net_gain_ci
    assert wide_high - wide_low > high - low


def test_identical_choices_are_unclear_and_have_no_detectable_gain() -> None:
    result = _compare([0.0] * 5, list("abcde"))
    assert (result.net_gain, result.net_gain_ci) == (0.0, (0.0, 0.0))
    assert result.reading == "unclear" and result.detectable_gain is None


def test_detectable_gain_shrinks_with_the_full_split() -> None:
    diff, groups = [1.0, 0.0] * 10, [f"g{i}" for i in range(20)]
    now, full = _compare(diff, groups), _compare(diff, groups, total=80)
    assert full.detectable_gain == pytest.approx(now.detectable_gain / 2, abs=1e-3)


def test_cascade_pays_for_every_attempt_against_the_baselines() -> None:
    rows = [_row(i, (False, True, True)) for i in range(4)]
    mid = np.ones((1, 4), dtype=int)
    results = compare_with_baselines(
        rows,
        {"Router v3": mid, "Cascade": mid},
        cascade_label="Cascade",
        cost_weight=0.3,
        total=4,
    )
    cost = {(c.candidate, c.baseline): c.cost_diff_vs_top for c in results}
    # Tier costs are 1, 2 and 10
    assert cost == {
        ("Router v3", "Always cheap"): 0.1,
        ("Router v3", "Always mid"): 0.0,
        ("Cascade", "Always cheap"): 0.2,
        ("Cascade", "Always mid"): 0.1,
    }


def test_results_are_averaged_over_fold_assignments() -> None:
    rows = [_row(i, (False, True, True)) for i in range(4)]
    split = np.array([[0] * 4, [1] * 4])  # Cheap in one assignment, mid in the other
    versus_cheap, _ = compare_with_baselines(
        rows, {"Router v3": split}, cascade_label="Cascade", cost_weight=0.3, total=4
    )
    assert versus_cheap.pass_rate_diff == 0.5
    assert versus_cheap.cost_diff_vs_top == 0.05


def test_verdict_needs_both_baselines_and_every_label() -> None:
    better = _compare([1.0] * 6, list("abcdef"))
    unclear = _compare([0.0] * 6, list("abcdef"), baseline="Always cheap")
    also_better = better.model_copy(update={"baseline": "Always cheap"})
    assert beats_both([better, unclear]) == []
    assert beats_both([better, also_better]) == ["Router v3"]

    def verdict(labeled: int, comparisons: list[BaselineComparison]) -> str:
        return baseline_verdict(
            FrontierReport(
                dry_run=False,
                test_queries_labeled=labeled,
                test_queries_total=6,
                train_queries_labeled=6,
                queries_total=12,
                cost_weight=0.3,
                points=[],
                comparisons=comparisons,
            )
        )

    assert verdict(5, [better, also_better]).startswith("No verdict")
    assert "Router v3" in verdict(6, [better, also_better])
    assert "no strategy" in verdict(6, [better, unclear])


def test_cross_validation_never_trains_on_the_query_it_routes(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Pairs of rows share a group, and must stay on the same side of every fold
    rows = []
    for i in range(40):
        row = _row(i, (i % 4 < 2, True, True))
        item = row.item.model_copy(update={"group_id": f"g{i // 2}"})
        rows.append(LabeledQuery(item, row.label))
    monkeypatch.setattr(frontier, "CV_REPEATS", 2)
    group = {r.item.query: r.item.group_id for r in rows}
    seen: list[set[str]] = []
    routed: list[str] = []
    train, predict = QueryMLRouter.train, QueryMLRouter.predict_proba

    def spy_train(examples: list, **kwargs: object) -> tuple:
        seen.append({ex.group_id for ex in examples})
        return train(examples, **kwargs)

    def spy_predict(self: QueryMLRouter, queries: list[str]) -> np.ndarray:
        assert not seen[-1] & {group[q] for q in queries}
        routed.extend(queries)
        return predict(self, queries)

    monkeypatch.setattr(QueryMLRouter, "train", spy_train)
    monkeypatch.setattr(QueryMLRouter, "predict_proba", spy_predict)
    confidence = np.array([[0.9 if i % 4 < 2 else 0.2, 0.9, 0.9] for i in range(40)])
    ranks = cross_validated_ranks(rows, confidence, cost_weight=0.3)

    assert len(seen) == 10  # 5 folds, twice
    assert sorted(routed) == sorted([*group, *group])  # Every query once per assignment
    assert set(ranks) == {"Router v1", "Router v2", "Router v3", "Cascade"}
    # The answer check separates the failures perfectly here, so the cascade escalates only those
    assert ranks["Cascade"].tolist() == [[0 if i % 4 < 2 else 1 for i in range(40)]] * 2
