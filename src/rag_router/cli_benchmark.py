"""CLI subcommands for the benchmark: build-dataset, label, train, evaluate and frontier."""

from __future__ import annotations

import argparse
import time
from collections import Counter
from pathlib import Path

from rich.console import Console
from rich.table import Table

from rag_router.config import EMBEDDING_BACKENDS, Settings
from rag_router.dataset import BenchmarkItem, BenchmarkPaths, QueryKind, build_benchmark
from rag_router.eval.frontier import (
    FRONTIER_COLUMNS,
    build_frontier,
    operating_points,
    point_row,
    save_frontier,
    tuned_cascade_threshold,
)
from rag_router.eval.policies import LabeledQuery, join_labels, to_training_examples
from rag_router.eval.report import (
    POLICY_COLUMNS,
    build_report,
    policy_row,
    save_report,
    verdict,
)
from rag_router.gateway import MissingAPIKeyError, TieredGateway
from rag_router.jsonl import read_jsonl
from rag_router.labeling.runner import LabelingRunner, text_hash
from rag_router.labeling.schemas import OracleLabel
from rag_router.rag.pipeline import RAGPipeline
from rag_router.routers import QueryMLRouter, RAGAwareRouter
from rag_router.routers.artifacts import DEFAULT_MODELS_DIR
from rag_router.routers.training import DEFAULT_COST_WEIGHT
from rag_router.schemas import ModelTier

console = Console()
QUOTA_POLL_SECONDS = 15 * 60


def _paths(args: argparse.Namespace) -> BenchmarkPaths:
    return BenchmarkPaths(root=Path(args.benchmark_dir))


def _models_dir(args: argparse.Namespace) -> Path:
    """Routers trained on simulated labels stay apart from real ones."""
    base = Path(args.models_dir)
    return base / "dry-run" if args.dry_run else base


def _load_items(paths: BenchmarkPaths) -> list[BenchmarkItem]:
    items = read_jsonl(paths.queries, BenchmarkItem)
    if not items:
        raise FileNotFoundError(f"{paths.queries} not found. Run `rag-router build-dataset`.")
    return items


def _load_labeled(args: argparse.Namespace, split: str) -> tuple[list[LabeledQuery], int]:
    paths = _paths(args)
    items = [i for i in _load_items(paths) if i.split == split]
    labels = read_jsonl(paths.runs(dry_run=args.dry_run) / "labels.jsonl", OracleLabel)
    return join_labels(items, labels), len(items)


def cmd_build_dataset(args: argparse.Namespace) -> int:
    paths = _paths(args)
    docs, items = build_benchmark(
        paths, base_corpus=Settings().corpus_path, refresh_hotpot=args.refresh_hotpot
    )
    table = Table(title=f"Benchmark: {len(items)} queries over {len(docs)} documents")
    for column in ("Bucket", "Kind", "Train", "Test"):
        table.add_column(column)
    counts = Counter((i.difficulty_bucket.value, i.kind.value, i.split) for i in items)
    for bucket, kind in dict.fromkeys((i.difficulty_bucket.value, i.kind.value) for i in items):
        table.add_row(
            bucket, kind, str(counts[bucket, kind, "train"]), str(counts[bucket, kind, "test"])
        )
    console.print(table)
    console.print(f"Wrote [cyan]{paths.corpus}[/cyan] and [cyan]{paths.queries}[/cyan]")
    return 0


def benchmark_pipeline(
    settings: Settings, paths: BenchmarkPaths, *, dry_run: bool
) -> tuple[RAGPipeline, str]:
    """Pipeline over the benchmark corpus, re-indexed whenever the corpus or settings change."""
    corpus_key = text_hash(
        paths.corpus.read_text(encoding="utf-8"),
        settings.embedding_backend,
        settings.embedding_model,
        str(settings.chunk_size_chars),
        str(settings.chunk_overlap_chars),
    )
    index_key = f"{settings.embedding_backend}-{corpus_key}"
    settings = settings.model_copy(
        update={"vector_index_dir": settings.vector_index_dir / f"benchmark-{index_key}"}
    )
    pipeline = RAGPipeline(
        settings=settings, gateway=TieredGateway(settings=settings, dry_run=dry_run)
    )
    if not (settings.vector_index_dir / "manifest.json").exists():
        console.print("Indexing the benchmark corpus...")
        pipeline.ingest(paths.corpus)
    return pipeline, f"{index_key}-k{settings.default_top_k}"


def cmd_label(args: argparse.Namespace) -> int:
    paths = _paths(args)
    items = _load_items(paths)
    settings = Settings()
    if args.backend:
        settings.embedding_backend = args.backend
    pipeline, index_key = benchmark_pipeline(settings, paths, dry_run=args.dry_run)
    run_dir = paths.runs(dry_run=args.dry_run)
    kinds = {QueryKind(k) for k in args.kind} if args.kind else None

    while True:
        try:
            runner = LabelingRunner(
                pipeline,
                run_dir,
                index_key=index_key,
                progress=lambda message: console.print(message, markup=False, highlight=False),
            )
            report = runner.run(items, limit=args.limit, kinds=kinds)
        except (MissingAPIKeyError, ValueError) as exc:
            console.print(f"[bold red]Error:[/bold red] {exc}")
            return 1
        console.print(
            f"Labeled [bold]{report.labeled}/{report.total}[/bold] | new completions: "
            f"{report.new_completions} | judge calls: {report.judge_calls}"
        )
        if report.judge_failures:
            console.print(f"[yellow]Unreadable judge replies:[/yellow] {report.judge_failures}")
        if report.interrupted_by:
            console.print(f"[yellow]Stopped by a provider error: {report.interrupted_by}.[/yellow]")
        # One host can run dry while the other finishes the work, so only wait if work is left
        waiting = not report.complete and bool(report.exhausted_models or report.interrupted_by)
        if not (args.wait and waiting):
            break
        console.print(f"Waiting {QUOTA_POLL_SECONDS // 60} minutes for quota to refill...")
        time.sleep(QUOTA_POLL_SECONDS)

    if not report.complete:
        console.print("Progress is saved. Run the same command again to continue.")
    _print_label_summary(join_labels(items, read_jsonl(runner.labels_path, OracleLabel)))
    return 0


def _print_label_summary(rows: list[LabeledQuery]) -> None:
    if not rows:
        return
    table = Table(title=f"Oracle labels so far ({len(rows)} queries)")
    for column in ("Kind", "N", "Cheap pass", "Mid pass", "Top pass", "Oracle c/m/t", "None pass"):
        table.add_column(column)
    kinds = list(dict.fromkeys(row.item.kind for row in rows))
    for name, subset in [
        *((k.value, [r for r in rows if r.item.kind is k]) for k in kinds),
        ("ALL", rows),
    ]:
        labels = [r.label for r in subset]
        oracle = Counter(label.oracle_tier for label in labels)
        table.add_row(
            name,
            str(len(labels)),
            *(f"{sum(x.outcomes[t].passed for x in labels) / len(labels):.0%}" for t in ModelTier),
            " / ".join(str(oracle[t]) for t in ModelTier),
            str(sum(not label.any_tier_passed for label in labels)),
        )
    console.print(table)
    truncated = sum(o.truncated for r in rows for o in r.label.outcomes.values())
    if truncated:
        console.print(f"[yellow]{truncated} answers hit the output token limit.[/yellow]")


def cmd_train(args: argparse.Namespace) -> int:
    rows, total = _load_labeled(args, "train")
    examples = to_training_examples(rows)
    try:
        v2, v2_oof, v2_cv = QueryMLRouter.train(examples, cost_weight=args.cost_weight)
    except ValueError as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    v3, v3_cv = RAGAwareRouter.train(
        examples, query_router=v2, v2_oof_proba=v2_oof, cost_weight=args.cost_weight
    )
    out = _models_dir(args)
    v3.save(out)

    table = Table(title=f"Cross-validation on {len(examples)} of {total} training queries")
    for column in ("Router", "Model", "Log loss", "Macro-F1", "Accuracy", "Utility", "Threshold"):
        table.add_column(column)
    for name, family, m in (
        ("v2", "logistic_regression", v2_cv),
        ("v3", v3.metadata["model_family"], v3_cv),
    ):
        table.add_row(
            name,
            family,
            f"{m.log_loss:.3f}",
            f"{m.macro_f1:.3f}",
            f"{m.accuracy:.1%}",
            f"{m.utility:.3f}",
            f"{m.threshold:.2f}",
        )
    console.print(table)
    console.print(f"Saved models to [cyan]{out}[/cyan]")
    return 0


def cmd_evaluate(args: argparse.Namespace) -> int:
    rows, total = _load_labeled(args, "test")
    try:
        report = build_report(rows, total=total, models_dir=_models_dir(args))
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    if report.dry_run:
        console.print("[bold yellow]DRY RUN: answers and scores are simulated.[/bold yellow]")
    if len(rows) < total:
        console.print(f"[yellow]Partial labels: {len(rows)} of {total} test queries.[/yellow]")
    table = Table(title=f"7 policies on {len(rows)} held-out queries")
    for column in POLICY_COLUMNS:
        table.add_column(column)
    for result in report.policies:
        table.add_row(*policy_row(result))
    console.print(table)
    console.print(verdict(report.v3_vs_v2), highlight=False)
    _, md_path = save_report(report, _paths(args).results)
    console.print(f"Full report with ablation and feature importance: [cyan]{md_path}[/cyan]")
    return 0


def cmd_frontier(args: argparse.Namespace) -> int:
    test_rows, total = _load_labeled(args, "test")
    train_rows, _ = _load_labeled(args, "train")
    try:
        report = build_frontier(
            test_rows,
            train_rows,
            total=total,
            run_dir=_paths(args).runs(dry_run=args.dry_run),
            models_dir=_models_dir(args),
            cost_weight=args.cost_weight,
        )
    except (ValueError, FileNotFoundError, RuntimeError) as exc:
        console.print(f"[bold red]Error:[/bold red] {exc}")
        return 1
    if report.dry_run:
        console.print("[bold yellow]DRY RUN: answers and scores are simulated.[/bold yellow]")
    if len(test_rows) < total:
        console.print(f"[yellow]Partial labels: {len(test_rows)} of {total} test queries.[/yellow]")
    table = Table(title=f"Tuned and fixed strategies on {len(test_rows)} held-out queries")
    for column in FRONTIER_COLUMNS:
        table.add_column(column)
    for point in operating_points(report):
        table.add_row(*point_row(point))
    console.print(table)
    threshold = tuned_cascade_threshold(report)
    console.print(
        f"Cascade threshold tuned on {len(train_rows)} training queries: "
        f"[bold]{threshold:.2f}[/bold]. Use it with "
        f"`rag-router query --router cascade --threshold {threshold:.2f}`."
    )
    for path in save_frontier(report, _paths(args).results):
        console.print(f"Wrote [cyan]{path}[/cyan]")
    return 0


def register(sub: argparse._SubParsersAction) -> None:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--benchmark-dir", default="data/benchmark", help="Benchmark root")

    p_build = sub.add_parser(
        "build-dataset", parents=[common], help="Compile the benchmark corpus and queries"
    )
    p_build.add_argument(
        "--refresh-hotpot", action="store_true", help="Download the HotpotQA subset again"
    )
    p_build.set_defaults(func=cmd_build_dataset)

    p_label = sub.add_parser(
        "label", parents=[common], help="Answer with all tiers, score, and assign oracle tiers"
    )
    p_label.add_argument("--limit", type=int, default=None, help="Only the first N queries")
    p_label.add_argument(
        "--kind", action="append", choices=[k.value for k in QueryKind], help="Repeatable filter"
    )
    p_label.add_argument("--dry-run", action="store_true", help="Simulate answers and scores")
    p_label.add_argument(
        "--wait", action="store_true", help="Keep running and wait for daily quota to refill"
    )
    p_label.add_argument("--backend", choices=EMBEDDING_BACKENDS, default=None)
    p_label.set_defaults(func=cmd_label)

    p_train = sub.add_parser("train", parents=[common], help="Train routers v2 and v3")
    p_eval = sub.add_parser(
        "evaluate", parents=[common], help="Compare 7 policies on the held-out split (no API calls)"
    )
    p_frontier = sub.add_parser(
        "frontier",
        parents=[common],
        help="Sweep thresholds and chart cost vs quality on the held-out split (no API calls)",
    )
    for parser in (p_train, p_frontier):
        parser.add_argument(
            "--cost-weight",
            type=float,
            default=DEFAULT_COST_WEIGHT,
            help="Pass rate worth giving up to save 100%% of always-top cost",
        )
    for parser, func in (
        (p_train, cmd_train),
        (p_eval, cmd_evaluate),
        (p_frontier, cmd_frontier),
    ):
        parser.add_argument("--models-dir", default=str(DEFAULT_MODELS_DIR))
        parser.add_argument("--dry-run", action="store_true", help="Use simulated labels")
        parser.set_defaults(func=func)
