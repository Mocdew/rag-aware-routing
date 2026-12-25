"""FastAPI HTTP gateway for RAG-aware routing, 3-tier comparison, and cost telemetry."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from rag_router.config import Settings
from rag_router.cost_logger import CostLogger
from rag_router.gateway import MissingAPIKeyError, TieredGateway
from rag_router.rag.pipeline import RAG_SYSTEM_PROMPT, RAGPipeline, format_rag_prompt
from rag_router.routers import (
    BaseRouter,
    FixedTierRouter,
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


class RetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=15)


class RetrieveResponse(BaseModel):
    retrieval: RetrievalResult
    decisions: dict[str, RoutingDecision]


class QueryRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    router: Literal["rag-heuristic", "query-only", "fixed"] = "rag-heuristic"
    tier: ModelTier = ModelTier.CHEAP
    top_k: int = Field(default=5, ge=1, le=15)
    dry_run: bool | None = None


class CounterfactualCost(BaseModel):
    actual_cost_usd: float
    always_top_cost_usd: float
    always_cheap_cost_usd: float
    savings_vs_top_usd: float
    savings_vs_top_pct: float


class QueryResponse(BaseModel):
    query: str
    router_name: str
    selected_tier: ModelTier
    routing_reason: str
    decisions: dict[str, RoutingDecision]
    retrieval: RetrievalResult
    generation: GenerationResult
    counterfactual: CounterfactualCost


class CompareRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4000)
    top_k: int = Field(default=5, ge=1, le=15)
    dry_run: bool | None = None


class CompareResponse(BaseModel):
    query: str
    retrieval: RetrievalResult
    decisions: dict[str, RoutingDecision]
    generations: dict[ModelTier, GenerationResult]
    rag_router_savings_pct: float


def _can_run_live(settings: Settings, tier: ModelTier | None = None) -> bool:
    tiers = [settings.tier_spec(tier)] if tier is not None else list(settings.all_tiers().values())
    for spec in tiers:
        if spec.model.startswith("groq/") and not settings.has_valid_groq_key():
            return False
        if spec.model.startswith("openrouter/") and not settings.has_valid_openrouter_key():
            return False
    return True


def _compute_counterfactual(
    settings: Settings,
    tier: ModelTier,
    actual_cost_usd: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> CounterfactualCost:
    top_pricing = settings.tier_spec(ModelTier.TOP).pricing
    cheap_pricing = settings.tier_spec(ModelTier.CHEAP).pricing
    _, _, top_cost = top_pricing.compute_cost(prompt_tokens, completion_tokens)
    _, _, cheap_cost = cheap_pricing.compute_cost(prompt_tokens, completion_tokens)
    if tier == ModelTier.TOP:
        top_cost = actual_cost_usd
    saved = max(0.0, top_cost - actual_cost_usd)
    pct = (saved / top_cost * 100.0) if top_cost > 0 else 0.0
    return CounterfactualCost(
        actual_cost_usd=actual_cost_usd,
        always_top_cost_usd=top_cost,
        always_cheap_cost_usd=cheap_cost,
        savings_vs_top_usd=saved,
        savings_vs_top_pct=pct,
    )


def create_app(
    settings: Settings | None = None,
    pipeline: RAGPipeline | None = None,
    static_dir: Path | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    rag_pipeline = pipeline or RAGPipeline(settings=cfg)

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
        _ensure_ready()
        retrieval = rag_pipeline.retrieve(req.query, top_k=req.top_k)

        rag_router = HeuristicRAGPreviewRouter(cfg.embedding_backend)
        qo_router = QueryOnlyRouter()
        decisions = {
            rag_router.name: rag_router.route(req.query, retrieval.features),
            qo_router.name: qo_router.route(req.query, retrieval.features),
        }

        active_router: BaseRouter
        if req.router == "rag-heuristic":
            active_router = rag_router
        elif req.router == "query-only":
            active_router = qo_router
        else:
            active_router = FixedTierRouter(req.tier)

        chosen = active_router.route(req.query, retrieval.features)
        use_dry_run = (
            req.dry_run
            if req.dry_run is not None
            else (not _can_run_live(cfg, chosen.tier))
        )

        gateway = TieredGateway(
            settings=cfg,
            cost_logger=CostLogger(cfg.cost_log_path),
            dry_run=use_dry_run,
        )
        rag_prompt = format_rag_prompt(req.query, retrieval.chunks)

        try:
            generation = gateway.generate(
                rag_prompt,
                tier=chosen.tier,
                system_prompt=RAG_SYSTEM_PROMPT,
                query_for_log=req.query,
                router_name=active_router.name,
                rag_latency_ms=retrieval.latency_ms,
                retrieval_features=retrieval.features,
            )
        except MissingAPIKeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        counterfactual = _compute_counterfactual(
            cfg,
            chosen.tier,
            generation.total_cost_usd,
            generation.prompt_tokens,
            generation.completion_tokens,
        )

        return QueryResponse(
            query=req.query,
            router_name=active_router.name,
            selected_tier=chosen.tier,
            routing_reason=chosen.reason,
            decisions=decisions,
            retrieval=retrieval,
            generation=generation,
            counterfactual=counterfactual,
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
        try:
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
        except MissingAPIKeyError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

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
