"""Benchmark report: 7 policies, per-source slices, and the evidence for retrieval features."""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel

from rag_router.eval.policies import (
    LabeledQuery,
    PairedDifference,
    PolicyResult,
    choose_tiers,
    compare_policies,
    evaluate_policy,
)
from rag_router.routers import QueryMLRouter, RAGAwareRouter, RuleBasedRouter
from rag_router.schemas import ModelTier


class BenchmarkReport(BaseModel):
    dry_run: bool
    test_queries_labeled: int
    test_queries_total: int
    unsolved_by_any_tier: int
    policies: list[PolicyResult]
    by_source: dict[str, list[PolicyResult]]
    v3_vs_v2: PairedDifference
    v3_model_family: str
    ablation: dict[str, dict[str, float]]
    permutation_importance: dict[str, float]


def build_report(rows: list[LabeledQuery], *, total: int, models_dir: Path) -> BenchmarkReport:
    if not rows:
        raise ValueError("No labeled test queries yet. Run `rag-router label` first.")
    v3 = RAGAwareRouter.load(models_dir)
    routers = [RuleBasedRouter(), QueryMLRouter.load(models_dir), v3]
    chosen = choose_tiers(rows, routers)

    by_source: dict[str, list[PolicyResult]] = {}
    for source in sorted({row.item.source for row in rows}):
        keep = [i for i, row in enumerate(rows) if row.item.source == source]
        subset = [rows[i] for i in keep]
        by_source[source] = [
            evaluate_policy(name, subset, [tiers[i] for i in keep])
            for name, tiers in chosen.items()
        ]
    return BenchmarkReport(
        dry_run=any(row.label.dry_run for row in rows),
        test_queries_labeled=len(rows),
        test_queries_total=total,
        unsolved_by_any_tier=sum(not row.label.any_tier_passed for row in rows),
        policies=[evaluate_policy(name, rows, tiers) for name, tiers in chosen.items()],
        by_source=by_source,
        v3_vs_v2=compare_policies(
            rows, chosen, candidate="router-v3-rag-aware", baseline="router-v2-query-ml"
        ),
        v3_model_family=v3.metadata["model_family"],
        ablation=v3.metadata["ablation"],
        permutation_importance=v3.metadata["permutation_importance"],
    )


POLICY_COLUMNS = (
    "Policy",
    "Pass rate (95% CI)",
    "Avg quality",
    "Total cost",
    "Cost / query",
    "Savings vs top",
    "Cheap / mid / top",
    "Oracle macro-F1",
    "Oracle accuracy",
)


def policy_row(r: PolicyResult) -> list[str]:
    low, high = r.pass_rate_ci
    return [
        r.policy,
        f"{r.pass_rate:.1%} ({low:.0%}-{high:.0%})",
        f"{r.avg_quality:.3f}",
        f"${r.total_cost_usd:.4f}",
        f"${r.cost_per_query_usd:.6f}",
        f"{r.savings_vs_top_pct:.1f}%",
        " / ".join(f"{r.tier_share[t]:.0%}" for t in ModelTier),
        f"{r.oracle_macro_f1:.3f}",
        f"{r.oracle_accuracy:.1%}",
    ]


def verdict(diff: PairedDifference) -> str:
    low, high = diff.pass_rate_ci
    cost_low, cost_high = diff.cost_diff_ci
    summary = (
        f"v3 vs v2: pass rate {diff.pass_rate_diff:+.1%} (95% CI {low:+.1%} to {high:+.1%}), "
        f"cost {diff.cost_diff_pct:+.1f}% (95% CI {cost_low:+.1f}% to {cost_high:+.1f}%)."
    )
    if not diff.conclusive:
        summary += " Neither difference is statistically clear on this test split."
    return summary


def markdown_table(header: tuple[str, ...], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + " --- |" * len(header)]
    return "\n".join([*lines, *("| " + " | ".join(row) + " |" for row in rows)])


def to_markdown(report: BenchmarkReport) -> str:
    parts = ["# Routing benchmark results", ""]
    if report.dry_run:
        parts += ["> **Dry run: answers and scores are simulated. Do not cite these numbers.**", ""]
    if report.test_queries_labeled < report.test_queries_total:
        parts += ["> **Small sample: only some test queries are labeled, so small gaps may be noise.**", ""]
    parts += [
        (f"Test queries: {report.test_queries_labeled} labeled of {report.test_queries_total}. "
        f"No tier passed on {report.unsolved_by_any_tier}."),
        "",
        "## Policies",
        "",
        markdown_table(POLICY_COLUMNS, [policy_row(r) for r in report.policies]),
        "",
        verdict(report.v3_vs_v2),
        "",
    ]
    for source, results in report.by_source.items():
        parts += [
            f"### {source} only ({results[0].queries} queries)",
            "",
            markdown_table(POLICY_COLUMNS, [policy_row(r) for r in results]),
            "",
        ]
    parts += [
        "## Do retrieval features help?",
        "",
        (f"Cross-validated on the training split with v3's model family "
        f"({report.v3_model_family}). Lower log loss is better."),
        "",
        markdown_table(
            ("Feature set", "Log loss", "Macro-F1", "Accuracy", "Utility"),
            [
                [name, *(f"{m[k]:.3f}" for k in ("log_loss", "macro_f1", "accuracy", "utility"))]
                for name, m in report.ablation.items()
            ],
        ),
        "",
        "Permutation importance (rise in held-out log loss when the feature is shuffled):",
        "",
        markdown_table(
            ("Feature", "Importance"),
            [[k, f"{v:+.4f}"] for k, v in report.permutation_importance.items()],
        ),
        "",
    ]
    return "\n".join(parts)


def save_report(report: BenchmarkReport, directory: Path) -> tuple[Path, Path]:
    directory.mkdir(parents=True, exist_ok=True)
    stem = "report-dry-run" if report.dry_run else "report"
    json_path, md_path = directory / f"{stem}.json", directory / f"{stem}.md"
    json_path.write_text(report.model_dump_json(indent=2) + "\n", encoding="utf-8")
    md_path.write_text(to_markdown(report), encoding="utf-8")
    return json_path, md_path
