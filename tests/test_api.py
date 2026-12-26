"""Integration tests for the FastAPI RAG-aware routing endpoints and QueryOnlyRouter."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from rag_router.api import create_app
from rag_router.config import Settings
from rag_router.routers import HeuristicRAGPreviewRouter, QueryOnlyRouter
from rag_router.schemas import ModelTier, RetrievalFeatures


def _make_test_client(tmp_path: Path) -> TestClient:
    repo_root = Path(__file__).resolve().parents[1]
    settings = Settings(
        groq_api_key=None,
        openrouter_api_key=None,
        embedding_backend="tfidf",
        corpus_path=repo_root / "data" / "sample_corpus" / "corpus.jsonl",
        vector_index_dir=tmp_path / "index",
        cost_log_path=tmp_path / "logs" / "cost_log.jsonl",
    )
    return TestClient(create_app(settings=settings))


def test_query_only_vs_rag_heuristic_on_weak_grounding() -> None:
    """Short out-of-domain query fools QueryOnlyRouter into CHEAP while RAG router escalates to TOP."""
    query = "What is the GraphQL subscription timeout on Starter?"
    weak_features = RetrievalFeatures(
        top_k=5,
        retrieved_count=5,
        top1_score=0.22,
        min_topk_score=0.14,
        mean_topk_score=0.18,
        std_topk_score=0.03,
        score_gap_1_2=0.01,
        score_gap_1_k=0.08,
        score_entropy=0.99,
        unique_doc_count=4,
        doc_dispersion=0.80,
        doc_entropy=0.86,
        query_char_len=len(query),
        query_word_count=len(query.split()),
        context_token_estimate=520,
    )

    qo_decision = QueryOnlyRouter().route(query, weak_features)
    rag_decision = HeuristicRAGPreviewRouter().route(query, weak_features)

    assert qo_decision.tier == ModelTier.CHEAP
    assert rag_decision.tier == ModelTier.TOP


def test_fastapi_health_retrieve_query_compare_and_logs(tmp_path: Path) -> None:
    client = _make_test_client(tmp_path)

    health = client.get("/api/health")
    assert health.status_code == 200
    body = health.json()
    assert body["status"] == "ok"
    assert body["indexed_chunks"] >= 15
    assert set(body["tiers"].keys()) == {"cheap", "mid", "top"}

    ret = client.post(
        "/api/retrieve",
        json={"query": "What is the Pro plan rate limit and burst cap?", "top_k": 5},
    )
    assert ret.status_code == 200
    ret_data = ret.json()
    assert len(ret_data["retrieval"]["chunks"]) == 5
    assert "rag-heuristic-preview" in ret_data["decisions"]
    assert "query-only-rules" in ret_data["decisions"]

    q_resp = client.post(
        "/api/query",
        json={
            "query": "What is the Pro plan rate limit and burst cap?",
            "router": "rag-heuristic",
            "dry_run": True,
        },
    )
    assert q_resp.status_code == 200
    q_data = q_resp.json()
    assert q_data["generation"]["dry_run"] is True
    assert q_data["counterfactual"]["always_top_cost_usd"] >= q_data["generation"]["total_cost_usd"]

    cmp_resp = client.post(
        "/api/compare",
        json={
            "query": "During a regional outage on strict-residency Enterprise, do webhook retries freeze?",
            "dry_run": True,
        },
    )
    assert cmp_resp.status_code == 200
    cmp_data = cmp_resp.json()
    assert set(cmp_data["generations"].keys()) == {"cheap", "mid", "top"}

    logs_resp = client.get("/api/logs")
    assert logs_resp.status_code == 200
    logs_data = logs_resp.json()
    assert logs_data["summary"]["total_requests"] == 4
    assert len(logs_data["records"]) == 4


def test_fastapi_serves_exported_nextjs_clean_urls(tmp_path: Path) -> None:
    repo_root = Path(__file__).resolve().parents[1]
    static_dir = tmp_path / "out"
    (static_dir / "_next" / "static").mkdir(parents=True)
    (static_dir / "index.html").write_text("<html>Home Benchmark</html>", encoding="utf-8")
    (static_dir / "playground.html").write_text("<html>Live Playground</html>", encoding="utf-8")
    (static_dir / "playground.txt").write_text("RSC_PAYLOAD", encoding="utf-8")
    (static_dir / "404.html").write_text("<html>Custom 404</html>", encoding="utf-8")
    (static_dir / "_next" / "static" / "app.js").write_text("console.log(1);", encoding="utf-8")

    settings = Settings(
        groq_api_key=None,
        embedding_backend="tfidf",
        corpus_path=repo_root / "data" / "sample_corpus" / "corpus.jsonl",
        vector_index_dir=tmp_path / "index",
        cost_log_path=tmp_path / "logs" / "cost_log.jsonl",
    )
    client = TestClient(create_app(settings=settings, static_dir=static_dir))

    assert "Home Benchmark" in client.get("/").text
    assert "Live Playground" in client.get("/playground").text
    assert client.get("/playground.txt").text == "RSC_PAYLOAD"
    assert client.get("/_next/static/app.js").status_code == 200
    assert client.get("/api/health").status_code == 200

    missing = client.get("/does-not-exist")
    assert missing.status_code == 404
    assert "Custom 404" in missing.text


def _query(client: TestClient, **body: object) -> dict:
    resp = client.post(
        "/api/query",
        json={
            "query": "What is the Pro plan rate limit and burst cap?",
            "dry_run": True,
            **body,
        },
    )
    assert resp.status_code == 200
    return resp.json()


def test_cascade_reaching_top_costs_more_than_always_top(tmp_path: Path) -> None:
    data = _query(_make_test_client(tmp_path), router="cascade", cascade_threshold=1.0)

    steps = data["cascade"]["steps"]
    assert [s["tier"] for s in steps] == ["cheap", "mid", "top"]
    assert [s["escalated"] for s in steps] == [True, True, False]
    total = sum(s["generation"]["total_cost_usd"] for s in steps)
    assert data["cascade"]["total_cost_usd"] == pytest.approx(total)
    assert data["cascade"]["total_latency_ms"] == pytest.approx(
        sum(s["generation"]["latency_ms"] for s in steps)
    )

    assert data["router_name"] == "cascade"
    assert data["selected_tier"] == "top"
    assert data["generation"] == steps[-1]["generation"]
    assert "below the 1 threshold" in data["routing_reason"]

    top_cost = steps[-1]["generation"]["total_cost_usd"]
    counterfactual = data["counterfactual"]
    assert counterfactual["actual_cost_usd"] == pytest.approx(total)
    assert counterfactual["always_top_cost_usd"] == pytest.approx(top_cost)
    assert counterfactual["savings_vs_top_usd"] == pytest.approx(top_cost - total)
    assert counterfactual["savings_vs_top_pct"] < 0


def test_cascade_keeps_first_answer_at_zero_threshold(tmp_path: Path) -> None:
    data = _query(_make_test_client(tmp_path), router="cascade", cascade_threshold=0)

    assert [s["tier"] for s in data["cascade"]["steps"]] == ["cheap"]
    assert data["cascade"]["steps"][0]["escalated"] is False
    assert data["selected_tier"] == "cheap"
    assert data["counterfactual"]["savings_vs_top_pct"] > 0


@pytest.mark.parametrize("threshold", [-0.1, 1.1])
def test_cascade_rejects_invalid_threshold(tmp_path: Path, threshold: float) -> None:
    resp = _make_test_client(tmp_path).post(
        "/api/query",
        json={"query": "hi", "router": "cascade", "cascade_threshold": threshold},
    )
    assert resp.status_code == 422


@pytest.mark.parametrize("router", ["rag-heuristic", "query-only", "fixed"])
def test_other_routers_have_no_cascade(tmp_path: Path, router: str) -> None:
    assert _query(_make_test_client(tmp_path), router=router)["cascade"] is None
