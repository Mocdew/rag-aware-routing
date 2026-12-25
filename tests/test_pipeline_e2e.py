"""End-to-end integration tests for RAG ingestion, FAISS persistence, and routing."""

from __future__ import annotations

from pathlib import Path

from rag_router.config import Settings
from rag_router.gateway import TieredGateway
from rag_router.rag.pipeline import RAGPipeline
from rag_router.routers import HeuristicRAGPreviewRouter
from rag_router.schemas import ModelTier


def test_end_to_end_rag_ingest_reload_and_tier_routing(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    corpus_path = repo_root / "data" / "sample_corpus" / "corpus.jsonl"

    settings = Settings(
        embedding_backend="tfidf",
        corpus_path=corpus_path,
        vector_index_dir=tmp_path / "index",
        cost_log_path=tmp_path / "logs" / "cost_log.jsonl",
    )
    gateway = TieredGateway(settings=settings, dry_run=True)
    pipeline = RAGPipeline(settings=settings, gateway=gateway)

    store = pipeline.ingest(persist=True)
    assert store.size >= 15

    # Verify fresh pipeline loads persisted FAISS index & TF-IDF state from disk
    reloaded_pipeline = RAGPipeline(
        settings=settings,
        gateway=TieredGateway(settings=settings, dry_run=True),
    )

    # 1. Explicit routing across all 3 tiers (Week 1 milestone)
    for tier in ModelTier:
        ans = reloaded_pipeline.answer("What is the Pro plan rate limit?", tier=tier, top_k=4)
        assert ans.selected_tier == tier
        assert ans.retrieval.chunks[0].chunk.doc_id == "limits-02"

    # 2. Preview RAG-aware router distinguishes greeting vs multi-doc query
    preview_router = HeuristicRAGPreviewRouter("tfidf")
    greeting_ans = reloaded_pipeline.answer("Hello!", router=preview_router, top_k=4)
    assert greeting_ans.selected_tier == ModelTier.CHEAP

    # 3. TF-IDF cutoffs: single-fact lookups go cheap; multi-doc and off-corpus questions escalate
    for query, expected in [
        ("What is the Pro plan rate limit and burst cap?", ModelTier.CHEAP),
        ("What is the default SDK timeout?", ModelTier.CHEAP),
        (
            "Do frozen webhook retries burn SLA credit eligibility during a strict-residency outage?",
            ModelTier.TOP,
        ),
        ("How do I configure SAML single sign-on with Okta?", ModelTier.TOP),
    ]:
        features = reloaded_pipeline.retrieve(query, top_k=5).features
        assert preview_router.route(query, features).tier == expected, query

    logged = gateway.cost_logger.read_all()
    assert len(logged) == 4
    assert all(rec.retrieval_features is not None for rec in logged)
