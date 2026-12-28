"""Cost-vs-quality frontier: replay five strategies over cached answers at zero API cost.

Operating thresholds come from the training split only: routers v2 and v3 keep the threshold they
were trained with, and the cascade threshold is tuned here on training queries. The other sweep
points show how the test split responds to the threshold. They are descriptive, and picking the
best of them would leak test data, so only tuned and fixed points are fair to compare.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterator
from pathlib import Path

import numpy as np

from rag_router.cascade.checker import check_answer
from rag_router.cascade.engine import CASCADE_NAME
from rag_router.eval.comparison import (
    MIN_NET_GAIN,
    BaselineComparison,
    beats_both,
    compare_to_baseline,
)
from rag_router.eval.frontier_chart import render_svg
from rag_router.eval.frontier_schemas import FrontierPoint, FrontierReport
from rag_router.eval.policies import (
    LabeledQuery,
    bootstrap_interval,
    bootstrap_resamples,
    to_training_examples,
)
from rag_router.eval.report import markdown_table
from rag_router.jsonl import read_jsonl
from rag_router.labeling.runner import text_hash
from rag_router.labeling.schemas import CompletionRecord, RetrievalRecord
from rag_router.rag.prompts import RAG_SYSTEM_PROMPT, format_rag_prompt
from rag_router.routers import QueryMLRouter, RAGAwareRouter, RuleBasedRouter
from rag_router.routers.rag_aware import feature_matrix
from rag_router.routers.training import (
    DEFAULT_COST_WEIGHT,
    SEED,
    TIERS,
    TrainingExample,
    cv_folds,
    decide,
    predict_tier_proba,
)
from rag_router.schemas import GenerationResult, ModelTier, RetrievalResult

SWEEP_GRID = tuple(round(i * 0.05, 2) for i in range(21))
FIXED_STRATEGY = "fixed"
# Fold assignments to average over; part of the v2 decision rule
CV_REPEATS = 10


# -- cached answers -----------------------------------------------------------------------------


class AnswerCache:
    """Finds the retrieval and answers that each label was scored on in the append-only caches."""

    def __init__(self, run_dir: Path, system_prompt: str = RAG_SYSTEM_PROMPT) -> None:
        self._system_prompt = system_prompt
        self._retrievals: dict[str, list[RetrievalResult]] = defaultdict(list)
        for r in read_jsonl(run_dir / "retrievals.jsonl", RetrievalRecord, skip_partial_tail=True):
            self._retrievals[r.query_id].append(r.retrieval)
        # Cost tells a relabeled or different model's answer to the same prompt apart
        self._completions = {
            (c.query_id, c.tier, c.prompt_hash, c.generation.total_cost_usd): c.generation
            for c in read_jsonl(
                run_dir / "completions.jsonl", CompletionRecord, skip_partial_tail=True
            )
        }

    def lookup(self, row: LabeledQuery) -> tuple[RetrievalResult, list[GenerationResult]]:
        """The label's retrieval and its answers in tier order."""
        item, label = row.item, row.label
        for retrieval in reversed(self._retrievals[item.query_id]):
            if retrieval.query != item.query or retrieval.features != label.features:
                continue
            prompt = format_rag_prompt(item.query, retrieval.chunks)
            prompt_hash = text_hash(self._system_prompt, prompt)
            answers = [
                self._completions.get(
                    (item.query_id, t, prompt_hash, label.outcomes[t].cost_usd)
                )
                for t in TIERS
            ]
            if None not in answers:
                return retrieval, answers
        raise ValueError(
            f"The cached answers for {item.query_id} do not match its label. "
            "Rerun `rag-router label` to bring them back in line."
        )


def confidence_matrix(rows: list[LabeledQuery], cache: AnswerCache) -> np.ndarray:
    """Answer-check confidence per query (rows) and tier (columns)."""
    matrix = np.zeros((len(rows), len(TIERS)))
    for i, row in enumerate(rows):
        retrieval, answers = cache.lookup(row)
        matrix[i] = [
            check_answer(row.item.query, retrieval.chunks, a).confidence for a in answers
        ]
    return matrix


# -- cascade replay -----------------------------------------------------------------------------


def cascade_ranks(confidence: np.ndarray, threshold: float) -> np.ndarray:
    """Rank of the tier where `run_cascade` would stop for each query."""
    accepted = confidence >= threshold
    accepted[:, -1] = True
    return accepted.argmax(axis=1)


def cascade_utility(
    ranks: np.ndarray, examples: list[TrainingExample], cost_weight: float
) -> float:
    """`routing_utility`, except that a query pays for every attempt up to its final tier."""
    rows = np.arange(len(examples))
    passed = np.array([ex.passed for ex in examples], dtype=float)
    cost = np.array([ex.cost_usd for ex in examples])
    top_cost = cost[:, -1].sum()
    spent = cost.cumsum(axis=1)[rows, ranks].sum()
    relative_cost = spent / top_cost if top_cost > 0 else 0.0
    return float(passed[rows, ranks].mean() - cost_weight * relative_cost)


def tune_cascade_threshold(
    confidence: np.ndarray, examples: list[TrainingExample], cost_weight: float
) -> float:
    """Best threshold on training queries; ties go to the lower one."""
    return max(
        SWEEP_GRID,
        key=lambda t: (
            round(cascade_utility(cascade_ranks(confidence, t), examples, cost_weight), 6),
            -t,
        ),
    )


# -- scoring ------------------------------------------------------------------------------------


def score_point(
    rows: list[LabeledQuery],
    ranks: np.ndarray,
    *,
    strategy: str,
    label: str,
    threshold: float | None = None,
    tuned: bool = False,
) -> FrontierPoint:
    """Score one final tier per query; the cascade also pays for the tiers below it."""

    def column(attr: str) -> np.ndarray:
        return np.array(
            [[float(getattr(r.label.outcomes[t], attr)) for t in TIERS] for r in rows]
        )

    idx = np.arange(len(rows))
    is_cascade = strategy == CASCADE_NAME
    cost, latency = column("cost_usd"), column("latency_ms")
    top_cost = cost[:, -1].sum()
    if is_cascade:
        cost, latency = cost.cumsum(axis=1), latency.cumsum(axis=1)
    passed = column("passed")[idx, ranks]
    spent = cost[idx, ranks].sum()
    return FrontierPoint(
        strategy=strategy,
        label=label,
        threshold=threshold,
        tuned=tuned,
        pass_rate=round(float(passed.mean()), 4),
        pass_rate_ci=bootstrap_interval(passed[bootstrap_resamples(len(rows))].mean(axis=1)),
        avg_quality=round(float(column("quality")[idx, ranks].mean()), 4),
        cost_per_query_usd=round(float(spent / len(rows)), 10),
        savings_vs_top_pct=round(float(1 - spent / top_cost) * 100, 2) if top_cost else 0.0,
        avg_latency_ms=round(float(latency[idx, ranks].mean()), 2),
        avg_calls=round(float(ranks.mean()) + 1, 4) if is_cascade else 1.0,
        tier_share={t: round(float((ranks == t.rank).mean()), 4) for t in TIERS},
        on_frontier=False,
    )


def sweep(
    rows: list[LabeledQuery],
    choose: Callable[[float], np.ndarray],
    *,
    strategy: str,
    label: str,
    tuned_threshold: float,
) -> Iterator[FrontierPoint]:
    """One point per threshold, skipping untuned ones that change no decision."""
    previous: np.ndarray | None = None
    for threshold in sorted({*SWEEP_GRID, float(tuned_threshold)}):
        ranks = choose(threshold)
        tuned = threshold == tuned_threshold
        if tuned or previous is None or not np.array_equal(ranks, previous):
            yield score_point(
                rows,
                ranks,
                strategy=strategy,
                label=f"{label} @ {threshold:.2f}",
                threshold=threshold,
                tuned=tuned,
            )
        previous = ranks


def cross_validated_ranks(
    rows: list[LabeledQuery], confidence: np.ndarray, *, cost_weight: float
) -> dict[str, np.ndarray]:
    """Final tier per fold assignment (rows) and query (columns), never seeing the query's group.

    Every fold repeats the whole procedure on the other folds: model selection, training, and
    tuning of the router and cascade thresholds. Router v1 has nothing to train.
    """
    examples = to_training_examples(rows)
    queries = [ex.query for ex in examples]
    v1 = RuleBasedRouter()
    ranks = {
        name: np.zeros((CV_REPEATS, len(rows)), dtype=int)
        for name in ("Router v2", "Router v3", "Cascade")
    }
    folds = [
        (repeat, *fold)
        for repeat in range(CV_REPEATS)
        for fold in cv_folds(examples, seed=SEED + repeat)
    ]
    for repeat, train_idx, held_out in folds:
        train = [examples[i] for i in train_idx]
        v2, oof, _ = QueryMLRouter.train(train, cost_weight=cost_weight)
        v3, _ = RAGAwareRouter.train(
            train, query_router=v2, v2_oof_proba=oof, cost_weight=cost_weight, diagnostics=False
        )
        held_queries = [queries[i] for i in held_out]
        v2_proba = v2.predict_proba(held_queries)
        x = feature_matrix(held_queries, [examples[i].features for i in held_out], v2_proba)
        ranks["Router v2"][repeat, held_out] = decide(v2_proba, v2.threshold)
        ranks["Router v3"][repeat, held_out] = decide(predict_tier_proba(v3.model, x), v3.threshold)
        threshold = tune_cascade_threshold(confidence[train_idx], train, cost_weight)
        ranks["Cascade"][repeat, held_out] = cascade_ranks(confidence[held_out], threshold)
    return {"Router v1": np.array([[v1.route(q).tier.rank for q in queries]]), **ranks}


def compare_with_baselines(
    rows: list[LabeledQuery],
    strategies: dict[str, np.ndarray],
    *,
    cascade_label: str,
    cost_weight: float,
    total: int,
) -> list[BaselineComparison]:
    """Every strategy against always cheap and always mid; the cascade pays for every attempt.

    Ranks have one row per fold assignment. Each query's results are averaged over the rows.
    """
    idx = np.arange(len(rows))
    passed = np.array([[r.label.outcomes[t].passed for t in TIERS] for r in rows], dtype=float)
    cost = np.array([[r.label.outcomes[t].cost_usd for t in TIERS] for r in rows])
    return [
        compare_to_baseline(
            candidate=label,
            baseline=f"Always {tier.value}",
            pass_diff=passed[idx, ranks].mean(axis=0) - passed[:, tier.rank],
            cost_diff=(cost.cumsum(axis=1) if label == cascade_label else cost)[idx, ranks].mean(
                axis=0
            )
            - cost[:, tier.rank],
            top_cost=cost[:, -1],
            groups=[r.item.group_id for r in rows],
            cost_weight=cost_weight,
            total=total,
        )
        for label, ranks in strategies.items()
        for tier in TIERS[:-1]
    ]


def _is_fair(p: FrontierPoint) -> bool:
    """True for points that never saw the test split: tuned on training data, or no threshold."""
    return p.tuned or p.threshold is None


def mark_frontier(points: list[FrontierPoint]) -> list[FrontierPoint]:
    """Flag the fair points that no other fair point dominates; exact ties both stay.

    Untuned sweep points are left out, or thresholds that got lucky on test would set the bar.
    """
    fair = [p for p in points if _is_fair(p)]

    def dominated(p: FrontierPoint) -> bool:
        return any(
            q.pass_rate >= p.pass_rate
            and q.cost_per_query_usd <= p.cost_per_query_usd
            and (q.pass_rate > p.pass_rate or q.cost_per_query_usd < p.cost_per_query_usd)
            for q in fair
        )

    return [
        p.model_copy(update={"on_frontier": _is_fair(p) and not dominated(p)}) for p in points
    ]


def _check_cost_weight(router: QueryMLRouter | RAGAwareRouter, cost_weight: float) -> None:
    """Thresholds tuned for different trade-offs would not be a fair comparison."""
    trained = router.metadata.get("cost_weight", cost_weight)
    if trained != cost_weight:
        raise ValueError(
            f"{router.name} was trained with cost weight {trained}, not {cost_weight}. "
            f"Pass --cost-weight {trained}, or retrain with `rag-router train "
            f"--cost-weight {cost_weight}`."
        )


def build_frontier(
    test_rows: list[LabeledQuery],
    train_rows: list[LabeledQuery],
    *,
    total: int,
    train_total: int,
    run_dir: Path,
    models_dir: Path,
    cost_weight: float = DEFAULT_COST_WEIGHT,
    system_prompt: str = RAG_SYSTEM_PROMPT,
) -> FrontierReport:
    for split, rows in (("test", test_rows), ("training", train_rows)):
        if not rows:
            raise ValueError(f"No labeled {split} queries yet. Run `rag-router label` first.")
    v1, v3 = RuleBasedRouter(), RAGAwareRouter.load(models_dir)
    v2 = v3.query_router
    for router in (v2, v3):
        _check_cost_weight(router, cost_weight)

    queries = [r.item.query for r in test_rows]
    v2_proba = v2.predict_proba(queries)
    v3_proba = predict_tier_proba(
        v3.model, feature_matrix(queries, [r.label.features for r in test_rows], v2_proba)
    )
    cache = AnswerCache(run_dir, system_prompt)
    confidence = confidence_matrix(test_rows, cache)
    train_confidence = confidence_matrix(train_rows, cache)
    cascade_threshold = tune_cascade_threshold(
        train_confidence, to_training_examples(train_rows), cost_weight
    )

    points = [
        score_point(
            test_rows,
            np.full(len(test_rows), tier.rank),
            strategy=FIXED_STRATEGY,
            label=f"Always {tier.value}",
        )
        for tier in TIERS
    ]
    v1_ranks = np.array([v1.route(q).tier.rank for q in queries])
    points.append(score_point(test_rows, v1_ranks, strategy=v1.name, label="Router v1"))
    for strategy, label, choose, tuned in (
        (v2.name, "Router v2", lambda t: decide(v2_proba, t), v2.threshold),
        (v3.name, "Router v3", lambda t: decide(v3_proba, t), v3.threshold),
        (CASCADE_NAME, "Cascade", lambda t: cascade_ranks(confidence, t), cascade_threshold),
    ):
        points += sweep(test_rows, choose, strategy=strategy, label=label, tuned_threshold=tuned)
    all_rows = [*train_rows, *test_rows]
    all_ranks = cross_validated_ranks(
        all_rows, np.vstack([train_confidence, confidence]), cost_weight=cost_weight
    )
    return FrontierReport(
        dry_run=any(r.label.dry_run for r in [*test_rows, *train_rows]),
        test_queries_labeled=len(test_rows),
        test_queries_total=total,
        train_queries_labeled=len(train_rows),
        queries_total=total + train_total,
        cost_weight=cost_weight,
        points=mark_frontier(points),
        comparisons=compare_with_baselines(
            all_rows,
            all_ranks,
            cascade_label="Cascade",
            cost_weight=cost_weight,
            total=total + train_total,
        ),
    )


# -- output -------------------------------------------------------------------------------------

FRONTIER_COLUMNS = (
    "Strategy",
    "Pass rate (95% CI)",
    "Avg quality",
    "Cost / query",
    "Savings vs top",
    "Latency",
    "Calls",
    "Cheap / mid / top",
    "Frontier",
)


COMPARISON_COLUMNS = (
    "Strategy",
    "Against",
    "Pass rate",
    "Cost, share of top",
    "Net gain (95% CI)",
    "Detectable gain",
    "Reading",
)


def comparison_row(c: BaselineComparison) -> list[str]:
    low, high = (100 * x for x in c.net_gain_ci)
    return [
        c.candidate,
        c.baseline,
        f"{100 * c.pass_rate_diff:+.1f} pts",
        f"{100 * c.cost_diff_vs_top:+.1f} pts",
        f"{100 * c.net_gain:+.1f} ({low:+.1f} to {high:+.1f})",
        "n/a" if c.detectable_gain is None else f"{100 * c.detectable_gain:.1f}",
        c.reading,
    ]


def baseline_verdict(report: FrontierReport) -> str:
    """The decision rule's answer, withheld until every question is labeled."""
    labeled = report.train_queries_labeled + report.test_queries_labeled
    if labeled < report.queries_total:
        return (
            f"No verdict: {labeled} of {report.queries_total} queries are labeled, and the rule "
            "applies only once all of them are."
        )
    winners = beats_both(report.comparisons)
    if not winners:
        return "Verdict: no strategy clearly beats both always cheap and always mid."
    return f"Verdict: beats both always cheap and always mid: {', '.join(winners)}."


def operating_points(report: FrontierReport) -> list[FrontierPoint]:
    """Fair points only: tuned thresholds first, then strategies without one."""
    return sorted(filter(_is_fair, report.points), key=lambda p: not p.tuned)


def tuned_cascade_threshold(report: FrontierReport) -> float:
    return next(
        p.threshold
        for p in report.points
        if p.strategy == CASCADE_NAME and p.tuned and p.threshold is not None
    )


def point_row(p: FrontierPoint) -> list[str]:
    low, high = p.pass_rate_ci
    return [
        p.label,
        f"{p.pass_rate:.1%} ({low:.0%}-{high:.0%})",
        f"{p.avg_quality:.3f}",
        f"${p.cost_per_query_usd:.6f}",
        f"{p.savings_vs_top_pct:.1f}%",
        f"{p.avg_latency_ms:,.0f} ms",
        f"{p.avg_calls:.2f}",
        " / ".join(f"{p.tier_share[t]:.0%}" for t in ModelTier),
        "yes" if p.on_frontier else "",
    ]


def to_markdown(report: FrontierReport) -> str:
    parts = ["# Cost vs quality frontier", ""]
    if report.dry_run:
        parts += ["> **Dry run: answers and scores are simulated. Do not cite these numbers.**", ""]
    if report.test_queries_labeled < report.test_queries_total:
        parts += ["> **Small sample: only some test queries are labeled, so small gaps may be noise.**", ""]
    swept = [p for p in report.points if not p.tuned and p.threshold is not None]
    parts += [
        (f"Test queries: {report.test_queries_labeled} labeled of {report.test_queries_total}. "
        f"Thresholds tuned on {report.train_queries_labeled} training queries with cost weight "
        f"{report.cost_weight:g}."),
        "",
        "## Operating points",
        "",
        "Tuned thresholds first, then strategies without one. These are the fair comparisons.",
        "",
        markdown_table(FRONTIER_COLUMNS, [point_row(p) for p in operating_points(report)]),
        "",
        "## Against the simple choices",
        "",
        ("Cross-validated over the training and test queries together: each query is routed by "
        f"routers trained and tuned without it or any query from the same source. Averaged over "
        f"{CV_REPEATS} random fold assignments."),
        "",
        baseline_verdict(report),
        "",
        markdown_table(COMPARISON_COLUMNS, [comparison_row(c) for c in report.comparisons]),
        "",
        (f"Net gain, in points, is extra pass rate plus {report.cost_weight:g} times the cost "
        f"saved as a share of always top. A strategy is better when it gains at least "
        f"{100 * MIN_NET_GAIN:g} points and the interval is above zero. Detectable gain is the "
        f"smallest true gain that all {report.queries_total} queries would find 80% of "
        "the time, estimated from these results."),
        "",
        "## Threshold sweeps",
        "",
        ("Descriptive only: these thresholds were not chosen on training data, so the best row "
        "here is not a fair result."),
        "",
        markdown_table(FRONTIER_COLUMNS, [point_row(p) for p in swept]),
        "",
        "## Notes",
        "",
        "- Cascade cost and latency add up every attempt; quality comes from the final answer.",
        ("- Frontier: no other operating point is at least as good and as cheap, and better on "
        "one of the two. Sweep points are not considered."),
        "- Confidence intervals are wide on a small split, so small gaps may be noise.",
        "- Thresholds that change no decision from the previous one are left out.",
        "",
    ]
    return "\n".join(parts)


def save_frontier(report: FrontierReport, directory: Path) -> tuple[Path, Path, Path]:
    """Write the JSON, Markdown and SVG versions, in that order."""
    directory.mkdir(parents=True, exist_ok=True)
    stem = "frontier-dry-run" if report.dry_run else "frontier"
    contents = {
        "json": report.model_dump_json(indent=2) + "\n",
        "md": to_markdown(report),
        "svg": render_svg(report),
    }
    paths = tuple(directory / f"{stem}.{suffix}" for suffix in contents)
    for path, text in zip(paths, contents.values(), strict=True):
        path.write_text(text, encoding="utf-8")
    return paths  # type: ignore[return-value]
