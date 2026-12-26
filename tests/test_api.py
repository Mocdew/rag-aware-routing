"""Integration tests for the FastAPI RAG-aware routing endpoints and QueryOnlyRouter."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from rag_router.api import create_app
from rag_router.config import Settings
from rag_router.gateway import DailyQuotaExceededError, MissingAPIKeyError, TieredGateway
from rag_router.rag.pipeline import RAGPipeline
from rag_router.routers import HeuristicRAGPreviewRouter, QueryOnlyRouter
from rag_router.schemas import ModelTier, RetrievalFeatures
from rag_router.strategies import StrategyRegistry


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


def _settings(tmp_path: Path, **overrides: object) -> Settings:
    repo_root = Path(__file__).resolve().parents[1]
    values: dict[str, object] = {
        "groq_api_key": None,
        "openrouter_api_key": None,
        "embedding_backend": "tfidf",
        "corpus_path": repo_root / "data" / "sample_corpus" / "corpus.jsonl",
        "models_dir": repo_root / "data" / "models",
        "vector_index_dir": tmp_path / "index",
        "cost_log_path": tmp_path / "logs" / "cost_log.jsonl",
    }
    return Settings(**{**values, **overrides})


@pytest.mark.parametrize(
    ("router", "name"),
    [
        ("v1", "router-v1-rules"),
        ("v2", "router-v2-query-ml"),
        ("v3", "router-v3-rag-aware"),
    ],
)
def test_benchmarked_routers_answer_queries(tmp_path: Path, router: str, name: str) -> None:
    client = TestClient(create_app(settings=_settings(tmp_path)))
    data = _query(client, router=router)

    assert data["router_name"] == name
    assert data["generation"]["tier"] == data["selected_tier"]
    assert data["cascade"] is None
    record = client.get("/api/logs").json()["records"][0]
    assert record["router_name"] == name


def test_only_v3_warns_about_an_unfamiliar_retrieval_setup(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=_settings(tmp_path)))

    assert "tfidf with top_k=5" in _query(client, router="v3")["warnings"][0]
    assert _query(client, router="v2")["warnings"] == []
    assert StrategyRegistry(Path("unused"), "fastembed").warnings("v3", 8) == []


def test_missing_models_only_disable_the_trained_routers(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=_settings(tmp_path, models_dir=tmp_path / "none")))

    routers = {r["id"]: r for r in client.get("/api/routers").json()}
    assert {name for name, r in routers.items() if not r["available"]} == {"v2", "v3"}

    for router in ("v2", "v3"):
        resp = client.post("/api/query", json={"query": "hi", "router": router, "dry_run": True})
        assert resp.status_code == 503
        assert "model file is missing" in resp.json()["detail"]
        assert str(tmp_path) not in resp.json()["detail"]
    assert _query(client, router="v1")["router_name"] == "router-v1-rules"


def test_unreadable_model_is_reported(tmp_path: Path) -> None:
    models = tmp_path / "models"
    models.mkdir()
    (models / "router_v2_query_ml.joblib").write_bytes(b"broken")
    (models / "router_v2_query_ml.json").write_text("not json", encoding="utf-8")
    client = TestClient(create_app(settings=_settings(tmp_path, models_dir=models)))

    resp = client.post("/api/query", json={"query": "hi", "router": "v2", "dry_run": True})
    assert resp.status_code == 503
    assert "could not be read" in resp.json()["detail"]


@pytest.mark.parametrize(
    "body",
    [
        {"query": "   "},
        {"query": "x" * 4001},
        {"query": "hi", "router": "v9"},
        {"query": "hi", "routr": "v3"},
        {"query": "hi", "top_k": 0},
        {"query": "hi", "router": "fixed", "tier": "huge"},
    ],
)
def test_query_rejects_invalid_input(tmp_path: Path, body: dict) -> None:
    client = TestClient(create_app(settings=_settings(tmp_path)))
    assert client.post("/api/query", json=body).status_code == 422


class _ProviderError(Exception):
    def __init__(self, status_code: int) -> None:
        super().__init__("provider message with private details")
        self.status_code = status_code


@pytest.mark.parametrize("path", ["/api/query", "/api/compare"])
@pytest.mark.parametrize(
    ("error", "status"),
    [
        (MissingAPIKeyError("GROQ_API_KEY is not set."), 400),
        (DailyQuotaExceededError("groq/test"), 429),
        (ModuleNotFoundError("No module named 'litellm'"), 503),
        (_ProviderError(429), 429),
        (_ProviderError(500), 502),
    ],
)
def test_generation_failures_become_clear_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, path: str, error: Exception, status: int
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        raise error

    monkeypatch.setattr(TieredGateway, "generate", fail)
    client = TestClient(create_app(settings=_settings(tmp_path)))
    resp = client.post(path, json={"query": "hi", "dry_run": False})
    assert resp.status_code == status
    assert "private details" not in resp.json()["detail"]


def test_missing_litellm_defaults_to_dry_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("rag_router.gateway.importlib.util.find_spec", lambda name: None)
    settings = _settings(
        tmp_path,
        groq_api_key="test-key",
        openrouter_api_key="test-key",
        tier_cheap_model="openrouter/some/model",
    )
    client = TestClient(create_app(settings=settings))

    assert client.get("/api/health").json()["live_capable"] is False
    resp = client.post("/api/query", json={"query": "hi"})
    assert resp.json()["generation"]["dry_run"] is True


def test_groq_answers_live_without_litellm(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent: list[dict] = []

    def fake_completion(**kwargs: object) -> SimpleNamespace:
        sent.append(kwargs)
        message = SimpleNamespace(content="600 RPM [limits-02]")
        return SimpleNamespace(
            choices=[SimpleNamespace(message=message, finish_reason="stop")],
            usage=SimpleNamespace(prompt_tokens=10, completion_tokens=5, total_tokens=15),
        )

    monkeypatch.setattr("rag_router.gateway.importlib.util.find_spec", lambda name: None)
    monkeypatch.setattr("rag_router.groq_direct.completion", fake_completion)
    client = TestClient(create_app(settings=_settings(tmp_path, groq_api_key="test-key")))

    assert client.get("/api/health").json()["live_capable"] is True
    generation = client.post("/api/query", json={"query": "hi"}).json()["generation"]
    assert generation["dry_run"] is False
    assert generation["text"] == "600 RPM [limits-02]"
    assert sent[0]["api_key"] == "test-key"


def test_live_call_limit_spares_dry_runs_and_other_visitors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def simulate(self: TieredGateway, prompt: str, *, tier: ModelTier, **_: object):
        return self._generate_dry_run(
            prompt=prompt, system_prompt=None, spec=self.settings.tier_spec(tier)
        )

    monkeypatch.setattr(TieredGateway, "generate", simulate)
    settings = _settings(tmp_path, live_calls_per_visitor_per_hour=3)
    client = TestClient(create_app(settings=settings))

    def ask(path: str, visitor: str, dry_run: bool = False) -> int:
        body = {"query": "hi", "dry_run": dry_run}
        headers = {"X-Forwarded-For": visitor}
        return client.post(path, json=body, headers=headers).status_code

    assert ask("/api/compare", "1.1.1.1") == 200  # Three calls
    assert ask("/api/query", "1.1.1.1") == 429
    assert ask("/api/query", "1.1.1.1", dry_run=True) == 200
    assert ask("/api/query", "2.2.2.2") == 200
    assert ask("/api/compare", "2.2.2.2") == 429


def test_logs_can_be_private(tmp_path: Path) -> None:
    client = TestClient(create_app(settings=_settings(tmp_path, expose_logs=False)))
    assert client.get("/api/logs").status_code == 404


def test_cerebras_tier_without_a_key_defaults_to_dry_run(tmp_path: Path) -> None:
    settings = _settings(
        tmp_path, groq_api_key="test-key", tier_cheap_model="cerebras/gpt-oss-120b"
    )
    client = TestClient(create_app(settings=settings))

    assert client.get("/api/health").json()["live_capable"] is False
    resp = client.post("/api/query", json={"query": "hi"})
    assert resp.status_code == 200
    assert resp.json()["generation"]["dry_run"] is True


def test_index_from_another_embedding_model_is_rebuilt(tmp_path: Path) -> None:
    settings = _settings(tmp_path)
    RAGPipeline(settings=settings).ingest()
    manifest = settings.vector_index_dir / "manifest.json"
    current = json.loads(manifest.read_text(encoding="utf-8"))
    manifest.write_text(json.dumps({**current, "embedder_name": "tfidf:1"}), encoding="utf-8")

    client = TestClient(create_app(settings=settings))
    assert client.get("/api/health").status_code == 200
    assert json.loads(manifest.read_text(encoding="utf-8")) == current


def test_simultaneous_first_requests_build_the_index_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    ingest, calls = RAGPipeline.ingest, []

    def slow_ingest(self: RAGPipeline, *args: object, **kwargs: object) -> object:
        calls.append(1)
        time.sleep(0.2)
        return ingest(self, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(RAGPipeline, "ingest", slow_ingest)
    client = TestClient(create_app(settings=_settings(tmp_path)))
    with ThreadPoolExecutor(4) as pool:
        responses = list(pool.map(lambda _: client.get("/api/health"), range(4)))
    assert [r.status_code for r in responses] == [200] * 4
    assert len(calls) == 1


def test_unknown_api_path_is_json_even_with_a_site(tmp_path: Path) -> None:
    site = tmp_path / "out"
    site.mkdir()
    (site / "404.html").write_text("<html>Custom 404</html>", encoding="utf-8")
    client = TestClient(create_app(settings=_settings(tmp_path), static_dir=site))

    resp = client.get("/api/nope")
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Unknown API endpoint"


def test_vercel_entrypoint_needs_neither_litellm_nor_labeling() -> None:
    code = (
        "import sys; sys.modules['litellm'] = None; sys.path.insert(0, 'api'); import index; "
        "from fastapi.testclient import TestClient; c = TestClient(index.app); "
        "r = c.post('/api/query', json={'query': 'What is the Pro rate limit?', "
        "'router': 'v3', 'dry_run': True}); assert r.status_code == 200, r.text; "
        "assert not any(m.startswith('rag_router.labeling') for m in sys.modules)"
    )
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run(
        [sys.executable, "-c", code], cwd=root, capture_output=True, text=True, check=False
    )
    assert done.returncode == 0, done.stderr
