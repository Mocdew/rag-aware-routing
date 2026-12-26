"""Command-line interface for RAG-aware LLM routing (Groq + LiteLLM + FAISS)."""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import httpx
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from rag_router import cli_benchmark
from rag_router.cascade import DEFAULT_CASCADE_THRESHOLD, CascadeResult, run_cascade
from rag_router.config import EMBEDDING_BACKENDS, Settings
from rag_router.cost_logger import CostLogger
from rag_router.gateway import DailyQuotaExceededError, MissingAPIKeyError, TieredGateway
from rag_router.rag.pipeline import IndexMismatchError, RAGPipeline
from rag_router.routers import (
    BaseRouter,
    FixedTierRouter,
    HeuristicRAGPreviewRouter,
    QueryMLRouter,
    QueryOnlyRouter,
    RAGAwareRouter,
    RuleBasedRouter,
)
from rag_router.routers.artifacts import DEFAULT_MODELS_DIR
from rag_router.schemas import GenerationResult, ModelTier, RetrievalFeatures, RetrievalResult

console = Console()


def _build_settings(embedding_backend: str | None = None) -> Settings:
    settings = Settings()
    if embedding_backend:
        settings.embedding_backend = embedding_backend  # type: ignore[assignment]
    return settings


def cmd_tiers(args: argparse.Namespace) -> int:
    settings = _build_settings()
    table = Table(title="Configured Model Tiers (LiteLLM / Groq)")
    table.add_column("Tier", style="bold cyan")
    table.add_column("LiteLLM Model Slug", style="white")
    table.add_column("Ref Input ($ / 1M tok)", justify="right", style="green")
    table.add_column("Ref Output ($ / 1M tok)", justify="right", style="green")

    tiers = settings.all_tiers()
    for tier, spec in tiers.items():
        table.add_row(
            tier.value.upper(),
            spec.model,
            f"${spec.pricing.input_usd_per_1m:.4f}",
            f"${spec.pricing.output_usd_per_1m:.4f}",
        )
    console.print(table)

    groq_status = (
        "[bold green]Configured[/bold green]"
        if settings.has_valid_groq_key()
        else "[bold yellow]Not configured (add GROQ_API_KEY to .env or use --dry-run)[/bold yellow]"
    )
    status_parts = [f"Groq API Key: {groq_status}"]
    if any(spec.model.startswith("openrouter/") for spec in tiers.values()):
        or_status = (
            "[bold green]Configured[/bold green]"
            if settings.has_valid_openrouter_key()
            else "[bold yellow]Not configured[/bold yellow]"
        )
        status_parts.append(f"OpenRouter API Key: {or_status}")
    status_parts.append(f"Embedding backend: [cyan]{settings.embedding_backend}[/cyan]")
    console.print(" | ".join(status_parts))
    return 0


def cmd_groq_models(args: argparse.Namespace) -> int:
    """Query Groq's /openai/v1/models endpoint to list live models enabled on this API key."""
    settings = _build_settings()
    if not settings.has_valid_groq_key():
        console.print(
            "[bold red]Error:[/bold red] GROQ_API_KEY is not set in .env. "
            "Create a free key at https://console.groq.com/keys first."
        )
        return 1

    key = (settings.groq_api_key or "").strip()
    try:
        resp = httpx.get(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {key}"},
            timeout=15.0,
        )
        resp.raise_for_status()
    except httpx.HTTPError as exc:
        console.print(f"[bold red]Failed to query Groq models API:[/bold red] {exc}")
        return 1

    data = resp.json().get("data", [])
    configured_raw = {
        spec.model.removeprefix("groq/")
        for spec in settings.all_tiers().values()
        if spec.model.startswith("groq/")
    }

    table = Table(title=f"Available Groq Models on Your Account ({len(data)} found)")
    table.add_column("Groq Model ID", style="white")
    table.add_column("LiteLLM Slug", style="cyan")
    table.add_column("Owner", style="dim")
    table.add_column("Context Window", justify="right", style="green")
    table.add_column("Active Tier?", justify="center")

    for item in sorted(data, key=lambda m: str(m.get("id", ""))):
        if item.get("active") is False:
            continue
        mid = str(item.get("id", ""))
        ctx = item.get("context_window")
        marker = "[bold green]YES[/bold green]" if mid in configured_raw else ""
        table.add_row(
            mid,
            f"groq/{mid}",
            str(item.get("owned_by", "")),
            f"{ctx:,}" if isinstance(ctx, int) else "-",
            marker,
        )

    console.print(table)
    missing = configured_raw - {str(m.get("id", "")) for m in data if m.get("active") is not False}
    if missing:
        console.print(
            "[bold yellow]Warning:[/bold yellow] Configured tier model(s) not returned by your Groq org: "
            + ", ".join(f"groq/{m}" for m in sorted(missing))
            + "\nUpdate TIER_CHEAP_MODEL / TIER_MID_MODEL / TIER_TOP_MODEL in .env to any active slug above."
        )
    return 0


def cmd_ingest(args: argparse.Namespace) -> int:
    settings = _build_settings(args.backend)
    corpus_path = Path(args.corpus) if args.corpus else settings.corpus_path
    pipeline = RAGPipeline(settings=settings)
    console.print(
        f"Ingesting corpus [bold]{corpus_path}[/bold] with embedder [cyan]{settings.embedding_backend}[/cyan]..."
    )
    store = pipeline.ingest(corpus_path=corpus_path, persist=True)
    console.print(
        f"[bold green]Success![/bold green] Indexed [bold]{store.size}[/bold] chunks "
        f"(dim={store.dimension}, backend={store.embedder_name}) -> [cyan]{settings.vector_index_dir}[/cyan]"
    )
    return 0


def _render_retrieval_features(features: RetrievalFeatures) -> None:
    ft = Table(title="RAG-Aware Retrieval Quality Features", show_header=True)
    ft.add_column("Signal", style="cyan")
    ft.add_column("Value", justify="right", style="bold white")
    ft.add_column("Signal", style="cyan")
    ft.add_column("Value", justify="right", style="bold white")

    ft.add_row(
        "top1_score",
        f"{features.top1_score:.4f}",
        "unique_doc_count",
        f"{features.unique_doc_count} / {features.retrieved_count}",
    )
    ft.add_row(
        "mean_topk_score",
        f"{features.mean_topk_score:.4f}",
        "doc_dispersion",
        f"{features.doc_dispersion:.4f}",
    )
    ft.add_row(
        "score_gap_1_2",
        f"{features.score_gap_1_2:.4f}",
        "doc_entropy",
        f"{features.doc_entropy:.4f}",
    )
    ft.add_row(
        "score_entropy",
        f"{features.score_entropy:.4f}",
        "query_words / ctx_tok",
        f"{features.query_word_count} / ~{features.context_token_estimate}",
    )
    console.print(ft)


def _build_router(args: argparse.Namespace, settings: Settings) -> BaseRouter:
    models_dir = Path(args.models_dir)
    if args.router == "v1":
        return RuleBasedRouter()
    if args.router == "v2":
        return QueryMLRouter.load(models_dir)
    if args.router == "v3":
        return RAGAwareRouter.load(models_dir)
    if args.router == "heuristic":
        return HeuristicRAGPreviewRouter(settings.embedding_backend)
    if args.router == "query-only":
        return QueryOnlyRouter()
    return FixedTierRouter(ModelTier(args.tier))


def _threshold(value: str) -> float:
    number = float(value)
    if not 0.0 <= number <= 1.0:
        raise argparse.ArgumentTypeError("must be between 0 and 1")
    return number


def _render_retrieval(retrieval: RetrievalResult) -> None:
    chunks_table = Table(title=f"Top-{len(retrieval.chunks)} Retrieved Chunks")
    chunks_table.add_column("#", justify="right", style="dim")
    chunks_table.add_column("Chunk ID", style="cyan")
    chunks_table.add_column("Title", style="white")
    chunks_table.add_column("Cosine Sim", justify="right", style="green")
    for sc in retrieval.chunks:
        chunks_table.add_row(
            str(sc.rank),
            escape(sc.chunk.chunk_id),
            escape(sc.chunk.title),
            f"{sc.score:.4f}",
        )
    console.print(chunks_table)
    _render_retrieval_features(retrieval.features)


def _render_answer(gen: GenerationResult) -> None:
    # Escaped, or Rich would read a citation such as [limits-02] as a style tag and drop it
    console.print(Panel(escape(gen.text), title="Answer", subtitle="DRY-RUN" if gen.dry_run else "LIVE"))


def _render_cascade(result: CascadeResult, retrieval: RetrievalResult) -> None:
    table = Table(title=f"Cascade Attempts (threshold {result.threshold:.2f})")
    table.add_column("Tier", style="bold cyan")
    table.add_column("Model", style="dim")
    table.add_column("Confidence", justify="right")
    table.add_column("Reason", style="white")
    table.add_column("Ref Cost (USD)", justify="right", style="green")
    table.add_column("LLM Latency", justify="right")
    table.add_column("Outcome")
    for step in result.steps:
        table.add_row(
            step.tier.value.upper(),
            step.generation.model,
            f"{step.check.confidence:.2f}",
            step.check.reason,
            f"${step.generation.total_cost_usd:.6f}",
            f"{step.generation.latency_ms:.1f} ms",
            "[yellow]escalated[/yellow]" if step.escalated else "[bold green]kept[/bold green]",
        )
    console.print(table)
    if result.interrupted_by:
        console.print(
            f"[yellow]The next tier failed ({result.interrupted_by}), so a low-confidence answer "
            "was kept.[/yellow]"
        )
    console.print(
        f"Answered by [bold cyan]{result.final.tier.value.upper()}[/bold cyan] after "
        f"{len(result.steps)} attempt(s) | "
        f"Total Ref Cost: [bold green]${result.total_cost_usd:.6f}[/bold green] | "
        f"Latency: RAG={retrieval.latency_ms:.1f}ms, LLM total={result.total_latency_ms:.1f}ms"
    )


def _open_pipeline(settings: Settings, *, dry_run: bool) -> RAGPipeline:
    """Pipeline over the saved index, building it from the sample corpus on first use."""
    pipeline = RAGPipeline(
        settings=settings, gateway=TieredGateway(settings=settings, dry_run=dry_run)
    )
    if not (settings.vector_index_dir / "manifest.json").exists():
        console.print("[yellow]No vector index found; ingesting sample corpus automatically...[/yellow]")
        pipeline.ingest(persist=True)
    return pipeline


def cmd_query(args: argparse.Namespace) -> int:
    settings = _build_settings(args.backend)
    use_cascade = args.router == "cascade"
    try:
        router = None if use_cascade else _build_router(args, settings)
    except RuntimeError as exc:  # Trained with a different scikit-learn version
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        return 1

    pipeline = _open_pipeline(settings, dry_run=args.dry_run)
    if use_cascade:
        retrieval = pipeline.retrieve(args.question, top_k=args.top_k)
        result = run_cascade(
            pipeline.gateway, args.question, retrieval, threshold=args.threshold
        )
        _render_retrieval(retrieval)
        _render_answer(result.final.generation)
        _render_cascade(result, retrieval)
        return 0

    resp = pipeline.answer(args.question, router=router, top_k=args.top_k)
    _render_retrieval(resp.retrieval)

    gen = resp.generation
    meta_line = (
        f"Router: [bold]{resp.router_name}[/bold] -> Tier: [bold cyan]{resp.selected_tier.value.upper()}[/bold cyan] "
        f"([dim]{gen.model}[/dim])\n"
        f"Reason: {resp.routing_reason}\n"
        f"Tokens: prompt={gen.prompt_tokens}, completion={gen.completion_tokens}, total={gen.total_tokens} | "
        f"Ref Cost: [bold green]${gen.total_cost_usd:.6f}[/bold green] ({gen.cost_source}) | "
        f"Latency: RAG={resp.retrieval.latency_ms:.1f}ms, LLM={gen.latency_ms:.1f}ms"
    )
    _render_answer(gen)
    console.print(Panel(meta_line, title="Routing & Cost Telemetry"))
    return 0


def cmd_compare_tiers(args: argparse.Namespace) -> int:
    settings = _build_settings(args.backend)
    pipeline = _open_pipeline(settings, dry_run=args.dry_run)

    table = Table(title=f"3-Tier Comparison: '{escape(args.question)}'")
    table.add_column("Tier", style="bold cyan")
    table.add_column("Model", style="white")
    table.add_column("Tokens (in/out)", justify="right")
    table.add_column("Ref Cost (USD)", justify="right", style="bold green")
    table.add_column("LLM Latency", justify="right")
    table.add_column("Answer Preview", style="dim")

    for tier in ModelTier:
        g = pipeline.answer(args.question, tier=tier, top_k=args.top_k).generation
        preview = g.text.replace("\n", " ")[:75] + ("..." if len(g.text) > 75 else "")
        table.add_row(
            tier.value.upper(),
            g.model,
            f"{g.prompt_tokens} / {g.completion_tokens}",
            f"${g.total_cost_usd:.6f}",
            f"{g.latency_ms:.1f} ms",
            escape(preview),
        )

    console.print(table)
    return 0


def cmd_stats(args: argparse.Namespace) -> int:
    settings = _build_settings()
    logger = CostLogger(settings.cost_log_path)
    summary = logger.summarize(
        top_pricing=settings.tier_spec(ModelTier.TOP).pricing,
        cheap_pricing=settings.tier_spec(ModelTier.CHEAP).pricing,
        include_dry_run=not args.live_only,
    )

    if summary.total_requests == 0:
        console.print(f"[yellow]No logged requests found at {settings.cost_log_path}.[/yellow]")
        return 0

    table = Table(title=f"Cost & Latency Summary ({settings.cost_log_path})")
    table.add_column("Tier", style="bold cyan")
    table.add_column("Requests", justify="right")
    table.add_column("Total Tokens", justify="right")
    table.add_column("Total Cost (USD)", justify="right", style="green")
    table.add_column("Avg Latency", justify="right")

    for tier in ModelTier:
        agg = summary.by_tier[tier]
        table.add_row(
            tier.value.upper(),
            str(agg.requests),
            f"{agg.total_tokens:,}",
            f"${agg.total_cost_usd:.6f}",
            f"{agg.avg_latency_ms:.1f} ms",
        )
    console.print(table)
    saved = summary.savings_vs_top_usd
    label, color = ("Saved vs TOP", "cyan") if saved >= 0 else ("Overspent vs TOP", "red")
    console.print(
        f"Total Requests: [bold]{summary.total_requests}[/bold] | "
        f"Actual Ref Spend: [bold green]${summary.actual_cost_usd:.6f}[/bold green] | "
        f"Counterfactual Always-TOP: [bold yellow]${summary.always_top_cost_usd:.6f}[/bold yellow] | "
        f"{label}: [bold {color}]${abs(saved):.6f} "
        f"({abs(summary.savings_vs_top_pct):.1f}%)[/bold {color}]"
    )
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-router",
        description="Cost-Aware LLM Routing for RAG (LiteLLM + Groq + FAISS)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_tiers = sub.add_parser("tiers", help="Show configured model tiers and pricing")
    p_tiers.set_defaults(func=cmd_tiers)

    p_groq = sub.add_parser(
        "groq-models",
        help="List live Groq models available on your GROQ_API_KEY and verify tier slugs",
    )
    p_groq.set_defaults(func=cmd_groq_models)

    p_ingest = sub.add_parser("ingest", help="Chunk, embed, and index the document corpus")
    p_ingest.add_argument("--corpus", type=str, default=None, help="Path to JSONL corpus")
    p_ingest.add_argument(
        "--backend",
        choices=EMBEDDING_BACKENDS,
        default=None,
        help="Override embedding backend",
    )
    p_ingest.set_defaults(func=cmd_ingest)

    p_query = sub.add_parser("query", help="Retrieve RAG context and query a chosen tier or router")
    p_query.add_argument("question", type=str, help="User query string")
    p_query.add_argument(
        "--tier",
        choices=[t.value for t in ModelTier],
        default=ModelTier.CHEAP.value,
        help="Explicit model tier when --router=fixed (default: cheap)",
    )
    p_query.add_argument(
        "--router",
        choices=["fixed", "query-only", "heuristic", "v1", "v2", "v3", "cascade"],
        default="fixed",
        help="fixed (--tier), query-only, heuristic, v1 (rules), v2 (query ML), v3 (RAG-aware ML) "
        "or cascade (start cheap, escalate on low confidence)",
    )
    p_query.add_argument(
        "--threshold",
        type=_threshold,
        default=DEFAULT_CASCADE_THRESHOLD,
        help="Confidence in [0, 1] that stops the cascade; only used with --router cascade "
        f"(default: {DEFAULT_CASCADE_THRESHOLD})",
    )
    p_query.add_argument(
        "--models-dir", default=str(DEFAULT_MODELS_DIR), help="Trained v2/v3 models"
    )
    p_query.add_argument("--top-k", type=int, default=None, help="Chunks to retrieve (default: 8)")
    p_query.add_argument("--dry-run", action="store_true", help="Simulate LLM call without API spend")
    p_query.add_argument(
        "--backend",
        choices=EMBEDDING_BACKENDS,
        default=None,
        help="Override embedding backend",
    )
    p_query.set_defaults(func=cmd_query)

    p_cmp = sub.add_parser("compare-tiers", help="Send one RAG query across all 3 tiers and log costs")
    p_cmp.add_argument("question", type=str, help="User query string")
    p_cmp.add_argument("--top-k", type=int, default=None, help="Chunks to retrieve (default: 8)")
    p_cmp.add_argument("--dry-run", action="store_true", help="Simulate LLM calls offline")
    p_cmp.add_argument(
        "--backend",
        choices=EMBEDDING_BACKENDS,
        default=None,
        help="Override embedding backend",
    )
    p_cmp.set_defaults(func=cmd_compare_tiers)

    p_stats = sub.add_parser("stats", help="Summarize logged token usage, spend, and savings vs TOP")
    p_stats.add_argument(
        "--live-only",
        action="store_true",
        help="Exclude dry-run records from summary",
    )
    p_stats.set_defaults(func=cmd_stats)

    p_serve = sub.add_parser("serve", help="Run the FastAPI gateway server for the web UI & API")
    p_serve.add_argument(
        "--host",
        type=str,
        default=os.environ.get("HOST") or "127.0.0.1",
        help="Bind host (default: $HOST or 127.0.0.1)",
    )
    p_serve.add_argument(
        "--port",
        type=int,
        default=os.environ.get("PORT") or 8000,
        help="Bind port (default: $PORT or 8000)",
    )
    p_serve.add_argument("--reload", action="store_true", help="Enable auto-reload for development")
    p_serve.set_defaults(func=cmd_serve)

    cli_benchmark.register(sub)

    return parser


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    console.print(
        f"Starting RAG-Aware Routing API on [bold cyan]http://{args.host}:{args.port}[/bold cyan]..."
    )
    uvicorn.run(
        "rag_router.api:app",
        host=args.host,
        port=args.port,
        reload=args.reload,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except (
        FileNotFoundError,
        IndexMismatchError,
        MissingAPIKeyError,
        DailyQuotaExceededError,
    ) as exc:
        console.print(f"[bold red]Error:[/bold red] {escape(str(exc))}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
