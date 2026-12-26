"""FastAPI HTTP gateway for RAG-aware routing, 3-tier comparison, and cost telemetry."""

from __future__ import annotations

import importlib.util
import logging
import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Annotated, Any

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from rag_router.cascade import (
    DEFAULT_CASCADE_THRESHOLD,
    CascadeResult,
    CascadeStep,
    run_cascade,
)
from rag_router.config import Settings
from rag_router.cost_logger import CostLogger
from rag_router.gateway import DailyQuotaExceededError, MissingAPIKeyError, TieredGateway
from rag_router.rag.pipeline import RAG_SYSTEM_PROMPT, RAGPipeline, format_rag_prompt
from rag_router.routers import (
    HeuristicRAGPreviewRouter,
    QueryOnlyRouter,
    RoutingDecision,
)
from rag_router.schemas import (
    CostRecord,
    GenerationResult,
    ModelTier,
    RetrievalResult,
)
from rag_router.strategies import (
    StrategyId,
    StrategyInfo,
    StrategyRegistry,
    StrategyUnavailableError,
)

logger = logging.getLogger(__name__)

QueryText = Annotated[
    str, StringConstraints(strip_whitespace=True, min_length=1, max_length=4000)
]


class ApiRequest(BaseModel):
    # A misspelled field would otherwise be ignored and quietly use the default router
    model_config = ConfigDict(extra="forbid")

    query: QueryText


class RetrieveRequest(ApiRequest):
    top_k: int = Field(default=5, ge=1, le=15)


class RetrieveResponse(BaseModel):
    retrieval: RetrievalResult
    decisions: dict[str, RoutingDecision]


class QueryRequest(ApiRequest):
    router: StrategyId = "rag-heuristic"
    tier: ModelTier = ModelTier.CHEAP
    cascade_threshold: float = Field(default=DEFAULT_CASCADE_THRESHOLD, ge=0.0, le=1.0)
    top_k: int = Field(default=5, ge=1, le=15)
    dry_run: bool | None = None


class CounterfactualCost(BaseModel):
    actual_cost_usd: float
    always_top_cost_usd: float
    always_cheap_cost_usd: float
    savings_vs_top_usd: float
    savings_vs_top_pct: float


class CascadeTrace(BaseModel):
    threshold: float
    total_cost_usd: float
    total_latency_ms: float
    steps: list[CascadeStep]
    interrupted_by: str | None = None


class QueryResponse(BaseModel):
    query: str
    router_name: str
    selected_tier: ModelTier
    routing_reason: str
    decisions: dict[str, RoutingDecision]
    retrieval: RetrievalResult
    generation: GenerationResult
    counterfactual: CounterfactualCost
    cascade: CascadeTrace | None = None
    warnings: list[str] = []


class CompareRequest(ApiRequest):
    top_k: int = Field(default=5, ge=1, le=15)
    dry_run: bool | None = None


class CompareResponse(BaseModel):
    query: str
    retrieval: RetrievalResult
    decisions: dict[str, RoutingDecision]
    generations: dict[ModelTier, GenerationResult]
    rag_router_savings_pct: float


def _can_run_live(settings: Settings, tier: ModelTier | None = None) -> bool:
    # Slim deployments such as the Vercel function leave LiteLLM out
    if importlib.util.find_spec("litellm") is None:
        return False
    tiers = [settings.tier_spec(tier)] if tier is not None else list(settings.all_tiers().values())
    for spec in tiers:
        if spec.model.startswith("groq/") and not settings.has_valid_groq_key():
            return False
        if spec.model.startswith("openrouter/") and not settings.has_valid_openrouter_key():
            return False
    return True


@contextmanager
def _generation_errors() -> Iterator[None]:
    """Turn generation failures into clear HTTP errors without exposing provider messages."""
    try:
        yield
    except MissingAPIKeyError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except DailyQuotaExceededError as exc:
        raise HTTPException(status_code=429, detail=str(exc)) from exc
    except ModuleNotFoundError as exc:
        raise HTTPException(
            status_code=503,
            detail="Live calls are not installed on this server. Send dry_run: true instead.",
        ) from exc
    except Exception as exc:
        logger.exception("Generation failed")
        if getattr(exc, "status_code", None) == 429:
            detail = "The model provider's rate limit was reached. Try again in a minute."
            raise HTTPException(status_code=429, detail=detail) from exc
        raise HTTPException(
            status_code=502, detail=f"The model call failed ({type(exc).__name__})."
        ) from exc


def _compute_counterfactual(
    settings: Settings,
    generation: GenerationResult,
    cascade_cost_usd: float | None = None,
) -> CounterfactualCost:
    """Price the returned answer at other tiers; a cascade can cost more than always-top."""
    tokens = (generation.prompt_tokens, generation.completion_tokens)
    top_pricing = settings.tier_spec(ModelTier.TOP).pricing
    cheap_pricing = settings.tier_spec(ModelTier.CHEAP).pricing
    _, _, top_cost = top_pricing.compute_cost(*tokens)
    _, _, cheap_cost = cheap_pricing.compute_cost(*tokens)
    if generation.tier == ModelTier.TOP:
        top_cost = generation.total_cost_usd
    if cascade_cost_usd is None:
        actual_cost_usd = generation.total_cost_usd
        saved = max(0.0, top_cost - actual_cost_usd)
    else:
        actual_cost_usd = cascade_cost_usd
        saved = top_cost - actual_cost_usd
    pct = (saved / top_cost * 100.0) if top_cost > 0 else 0.0
    return CounterfactualCost(
        actual_cost_usd=actual_cost_usd,
        always_top_cost_usd=top_cost,
        always_cheap_cost_usd=cheap_cost,
        savings_vs_top_usd=saved,
        savings_vs_top_pct=pct,
    )


def _cascade_reason(result: CascadeResult) -> str:
    final = result.final
    label = "simulated confidence" if final.generation.dry_run else "confidence"
    limit = f"{result.threshold:.4g}"
    missed = " and ".join(
        f"{s.tier.value} ({s.check.confidence:.4g})" for s in result.steps if s.escalated
    )
    if result.interrupted_by:
        return (
            f"The {final.tier.value} answer was kept below the {limit} threshold because the "
            f"next tier failed ({result.interrupted_by})."
        )
    if not missed:
        return (
            f"The {final.tier.value} answer was kept because its {label} of "
            f"{final.check.confidence:.4g} met the {limit} threshold."
        )
    if final.tier == ModelTier.TOP:
        return (
            f"The {label} of {missed} was below the {limit} threshold, "
            "so the top tier gave the final answer."
        )
    return (
        f"The {label} of {missed} was below the {limit} threshold, so the question went to "
        f"{final.tier.value}, which met it with {final.check.confidence:.4g}."
    )


def create_app(
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    rag_pipeline = pipeline or RAGPipeline(settings=cfg)
    strategies = StrategyRegistry(cfg.models_dir, cfg.embedding_backend)

    api = FastAPI(
        title="RAG-Aware LLM Routing API",
        version="0.1.0",
        description="Retrieve-first LLM gateway exposing retrieval signals, routing traces, and cost logs.",
    )

    raw_origins = os.environ.get("RAG_ROUTER_CORS_ORIGINS", "")
    origins = [o.strip() for o in raw_origins.split(",") if o.strip()] or ["*"]
    api.add_middleware(
        CORSMiddleware,
        allow_origins=origins,
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _ensure_ready() -> None:
        if rag_pipeline.vector_store is not None:
            return
        manifest = cfg.vector_index_dir / "manifest.json"
        if not manifest.exists():
            rag_pipeline.ingest(persist=True)
            return
        try:
            store = rag_pipeline.ensure_index_loaded()
        except (FileNotFoundError, ValueError, KeyError):
            rag_pipeline.ingest(persist=True)
            return
        if not store.embedder_name.startswith(f"{cfg.embedding_backend}:"):
            rag_pipeline.vector_store = None
            rag_pipeline.ingest(persist=True)

    @api.get("/api/health")
    def get_health() -> dict[str, Any]:
        _ensure_ready()
        store = rag_pipeline.ensure_index_loaded()
        return {
            "status": "ok",
            "live_capable": _can_run_live(cfg),
            "groq_configured": cfg.has_valid_groq_key(),
            "openrouter_configured": cfg.has_valid_openrouter_key(),
            "embedding_backend": cfg.embedding_backend,
            "embedding_model": cfg.embedding_model,
            "indexed_chunks": store.size,
            "tiers": {
                tier.value: {
                    "tier": tier.value,
                    "model": spec.model,
                    "input_usd_per_1m": spec.pricing.input_usd_per_1m,
                    "output_usd_per_1m": spec.pricing.output_usd_per_1m,
                }
                for tier, spec in cfg.all_tiers().items()
            },
        }

    @api.get("/api/tiers")
    def get_tiers() -> list[dict[str, Any]]:
        return [
            {
                "tier": tier.value,
                "model": spec.model,
                "input_usd_per_1m": spec.pricing.input_usd_per_1m,
                "output_usd_per_1m": spec.pricing.output_usd_per_1m,
                "max_tokens": spec.max_tokens,
                "temperature": spec.temperature,
            }
            for tier, spec in cfg.all_tiers().items()
        ]

    @api.get("/api/routers", response_model=list[StrategyInfo])
    def get_routers() -> list[StrategyInfo]:
        return strategies.describe()

    @api.post("/api/retrieve", response_model=RetrieveResponse)
    def post_retrieve(req: RetrieveRequest) -> RetrieveResponse:
        _ensure_ready()
        retrieval = rag_pipeline.retrieve(req.query, top_k=req.top_k)
        rag_router = HeuristicRAGPreviewRouter(cfg.embedding_backend)
        qo_router = QueryOnlyRouter()
        return RetrieveResponse(
            retrieval=retrieval,
            decisions={
                rag_router.name: rag_router.route(req.query, retrieval.features),
                qo_router.name: qo_router.route(req.query, retrieval.features),
            },
        )

    @api.post("/api/query", response_model=QueryResponse)
    def post_query(req: QueryRequest) -> QueryResponse:
        try:
            active_router = strategies.get(req.router, req.tier)
        except StrategyUnavailableError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        _ensure_ready()
        retrieval = rag_pipeline.retrieve(req.query, top_k=req.top_k)

        rag_router = HeuristicRAGPreviewRouter(cfg.embedding_backend)
        qo_router = QueryOnlyRouter()
        decisions = {
            rag_router.name: rag_router.route(req.query, retrieval.features),
            qo_router.name: qo_router.route(req.query, retrieval.features),
        }

        # A cascade picks its tier after generation and may need all three
        chosen = active_router.route(req.query, retrieval.features) if active_router else None
        use_dry_run = (
            req.dry_run
            if req.dry_run is not None
            else (not _can_run_live(cfg, chosen.tier if chosen else None))
        )

        gateway = TieredGateway(
            settings=cfg,
            cost_logger=CostLogger(cfg.cost_log_path),
            dry_run=use_dry_run,
        )

        cascade: CascadeTrace | None = None
        with _generation_errors():
            if active_router is None or chosen is None:
                result = run_cascade(
                    gateway, req.query, retrieval, threshold=req.cascade_threshold
                )
                generation = result.final.generation
                router_name = req.router
                reason = _cascade_reason(result)
                cascade = CascadeTrace(
                    threshold=result.threshold,
                    total_cost_usd=result.total_cost_usd,
                    total_latency_ms=result.total_latency_ms,
                    steps=result.steps,
                    interrupted_by=result.interrupted_by,
                )
            else:
                router_name = active_router.name
                reason = chosen.reason
                generation = gateway.generate(
                    format_rag_prompt(req.query, retrieval.chunks),
                    tier=chosen.tier,
                    system_prompt=RAG_SYSTEM_PROMPT,
                    query_for_log=req.query,
                    router_name=router_name,
                    rag_latency_ms=retrieval.latency_ms,
                    retrieval_features=retrieval.features,
                )

        return QueryResponse(
            query=req.query,
            router_name=router_name,
            selected_tier=generation.tier,
            routing_reason=reason,
            decisions=decisions,
            retrieval=retrieval,
            generation=generation,
            counterfactual=_compute_counterfactual(
                cfg, generation, cascade.total_cost_usd if cascade else None
            ),
            cascade=cascade,
            warnings=strategies.warnings(req.router, req.top_k),
        )

    @api.post("/api/compare", response_model=CompareResponse)
    def post_compare(req: CompareRequest) -> CompareResponse:
        _ensure_ready()
        retrieval = rag_pipeline.retrieve(req.query, top_k=req.top_k)

        rag_router = HeuristicRAGPreviewRouter(cfg.embedding_backend)
        qo_router = QueryOnlyRouter()
        rag_decision = rag_router.route(req.query, retrieval.features)
        decisions = {
            rag_router.name: rag_decision,
            qo_router.name: qo_router.route(req.query, retrieval.features),
        }

        use_dry_run = (
            req.dry_run if req.dry_run is not None else (not _can_run_live(cfg))
        )
        gateway = TieredGateway(
            settings=cfg,
            cost_logger=CostLogger(cfg.cost_log_path),
            dry_run=use_dry_run,
        )
        rag_prompt = format_rag_prompt(req.query, retrieval.chunks)

        generations: dict[ModelTier, GenerationResult] = {}
        with _generation_errors():
            for tier in ModelTier:
                generations[tier] = gateway.generate(
                    rag_prompt,
                    tier=tier,
                    system_prompt=RAG_SYSTEM_PROMPT,
                    query_for_log=req.query,
                    router_name=f"compare-{tier.value}",
                    rag_latency_ms=retrieval.latency_ms,
                    retrieval_features=retrieval.features,
                )

        top_cost = generations[ModelTier.TOP].total_cost_usd
        picked_cost = generations[rag_decision.tier].total_cost_usd
        savings_pct = (
            max(0.0, (top_cost - picked_cost) / top_cost * 100.0)
            if top_cost > 0
            else 0.0
        )

        return CompareResponse(
            query=req.query,
            retrieval=retrieval,
            decisions=decisions,
            generations=generations,
            rag_router_savings_pct=savings_pct,
        )

    @api.get("/api/logs")
    def get_logs(
        limit: int = Query(default=50, ge=1, le=500),
        include_dry_run: bool = Query(default=True),
    ) -> dict[str, Any]:
        logger = CostLogger(cfg.cost_log_path)
        records: list[CostRecord] = logger.read_all(include_dry_run=include_dry_run)
        summary = logger.summarize(
            top_pricing=cfg.tier_spec(ModelTier.TOP).pricing,
            cheap_pricing=cfg.tier_spec(ModelTier.CHEAP).pricing,
            include_dry_run=include_dry_run,
        )
        recent = list(reversed(records[-limit:]))
        return {
            "summary": {
                "total_requests": summary.total_requests,
                "total_tokens": summary.total_tokens,
                "actual_cost_usd": summary.actual_cost_usd,
                "always_top_cost_usd": summary.always_top_cost_usd,
                "always_cheap_cost_usd": summary.always_cheap_cost_usd,
                "savings_vs_top_usd": summary.savings_vs_top_usd,
                "savings_vs_top_pct": summary.savings_vs_top_pct,
                "by_tier": {
                    t.value: {
                        "requests": agg.requests,
                        "total_tokens": agg.total_tokens,
                        "total_cost_usd": agg.total_cost_usd,
                        "avg_cost_usd": agg.avg_cost_usd,
                        "avg_latency_ms": agg.avg_latency_ms,
                    }
                    for t, agg in summary.by_tier.items()
                },
            },
            "records": [r.model_dump(mode="json") for r in recent],
        }

    resolved_static = (
        static_dir
        if static_dir is not None
        else Path(os.environ.get("RAG_ROUTER_STATIC_DIR", "web/out"))
    )
    if resolved_static.is_dir():
        static_root = resolved_static.resolve()
        next_assets = static_root / "_next"
        if next_assets.is_dir():
            api.mount("/_next", StaticFiles(directory=str(next_assets)), name="next-assets")

        @api.get("/{full_path:path}", include_in_schema=False)
        def serve_frontend(full_path: str) -> FileResponse:
            rel = full_path.strip("/")
            if rel == "api" or rel.startswith("api/"):
                raise HTTPException(status_code=404, detail="Unknown API endpoint")
            candidates: list[Path] = []
            if not rel:
                candidates.append(static_root / "index.html")
            else:
                candidates.extend(
                    [
                        static_root / rel,
                        static_root / f"{rel}.html",
                        static_root / rel / "index.html",
                    ]
                )

            for cand in candidates:
                resolved = cand.resolve()
                if resolved.is_relative_to(static_root) and resolved.is_file():
                    return FileResponse(resolved)

            not_found_page = static_root / "404.html"
            if not_found_page.is_file():
                return FileResponse(not_found_page, status_code=404)
            raise HTTPException(status_code=404, detail="Not Found")

    return api


app = create_app()
