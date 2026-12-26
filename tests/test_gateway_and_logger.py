"""Unit tests for TieredGateway (Groq + OpenRouter), pricing math, rate-limit retries, and CostLogger."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from rag_router.config import Settings
from rag_router.cost_logger import CostLogger
from rag_router.gateway import MissingAPIKeyError, TieredGateway
from rag_router.schemas import ModelTier


def test_tier_escalation_order() -> None:
    assert ModelTier.CHEAP.next_tier() == ModelTier.MID
    assert ModelTier.MID.next_tier() == ModelTier.TOP
    assert ModelTier.TOP.next_tier() is None


def test_dry_run_all_three_tiers_logs_monotonic_costs(tmp_path: Path) -> None:
    log_file = tmp_path / "cost_log.jsonl"
    settings = Settings(cost_log_path=log_file, groq_api_key=None)
    logger = CostLogger(log_file)
    gateway = TieredGateway(settings=settings, cost_logger=logger, dry_run=True)

    prompt = "Explain how NexusCloud rate limiting and burst credits work on the Pro plan."
    res_cheap = gateway.generate(prompt, tier=ModelTier.CHEAP)
    res_mid = gateway.generate(prompt, tier=ModelTier.MID)
    res_top = gateway.generate(prompt, tier=ModelTier.TOP)

    assert res_cheap.total_cost_usd < res_mid.total_cost_usd < res_top.total_cost_usd

    records = logger.read_all()
    assert len(records) == 3
    assert [r.tier for r in records] == [ModelTier.CHEAP, ModelTier.MID, ModelTier.TOP]

    summary = logger.summarize(
        top_pricing=settings.tier_spec(ModelTier.TOP).pricing,
        cheap_pricing=settings.tier_spec(ModelTier.CHEAP).pricing,
    )
    assert summary.total_requests == 3
    assert summary.actual_cost_usd < summary.always_top_cost_usd
    assert summary.savings_vs_top_pct > 30.0


def test_live_mode_raises_without_groq_key(tmp_path: Path) -> None:
    settings = Settings(cost_log_path=tmp_path / "cost.jsonl", groq_api_key="")
    gateway = TieredGateway(settings=settings, dry_run=False)
    with pytest.raises(MissingAPIKeyError, match="GROQ_API_KEY"):
        gateway.generate("Hello!", tier=ModelTier.CHEAP)


def test_live_mode_calls_litellm_with_groq_and_logs_cost(tmp_path: Path) -> None:
    log_file = tmp_path / "live_cost.jsonl"
    settings = Settings(
        cost_log_path=log_file,
        groq_api_key="gsk_test_valid_groq_key",
    )
    gateway = TieredGateway(settings=settings, dry_run=False)

    fake_response = SimpleNamespace(
        model="openai/gpt-oss-20b",
        choices=[SimpleNamespace(message=SimpleNamespace(content="Pro plan allows 600 RPM [limits-02]."))],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=40, total_tokens=240, cost=None),
    )

    with patch("litellm.completion", return_value=fake_response) as mock_comp:
        result = gateway.generate(
            "What is the Pro plan RPM?",
            tier=ModelTier.MID,
            system_prompt="Answer concisely.",
        )

    mock_comp.assert_called_once()
    call_kwargs = mock_comp.call_args.kwargs
    assert call_kwargs["model"] == settings.tier_mid_model
    assert call_kwargs["model"].startswith("groq/")
    assert call_kwargs["api_key"] == "gsk_test_valid_groq_key"
    assert result.prompt_tokens == 200
    assert result.completion_tokens == 40
    assert result.total_cost_usd > 0
    assert len(gateway.cost_logger.read_all()) == 1


def test_live_mode_retries_on_groq_rate_limit(tmp_path: Path) -> None:
    settings = Settings(
        cost_log_path=tmp_path / "retry_cost.jsonl",
        groq_api_key="gsk_test_valid_groq_key",
        max_retries_on_rate_limit=2,
        rate_limit_base_delay_s=0.1,
    )
    gateway = TieredGateway(settings=settings, dry_run=False)

    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Recovered after 429."))],
        usage=SimpleNamespace(prompt_tokens=50, completion_tokens=10, total_tokens=60, cost=None),
    )
    rate_err = litellm.RateLimitError(
        message="Rate limit reached for model",
        llm_provider="groq",
        model=settings.tier_cheap_model,
    )

    with (
        patch("rag_router.gateway.time.sleep") as mock_sleep,
        patch(
            "litellm.completion",
            side_effect=[rate_err, fake_response],
        ) as mock_comp,
    ):
        result = gateway.generate("Hi", tier=ModelTier.CHEAP)

    assert mock_comp.call_count == 2
    mock_sleep.assert_called_once()
    assert result.text == "Recovered after 429."


def test_missing_usage_estimate_counts_the_system_prompt(tmp_path: Path) -> None:
    settings = Settings(cost_log_path=tmp_path / "cost.jsonl", groq_api_key="gsk_test")
    response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Hello."))], usage=None
    )
    with patch("litellm.completion", return_value=response):
        result = TieredGateway(settings=settings).generate("Hi", system_prompt="x" * 400)
    assert result.prompt_tokens >= 100


def test_cost_log_survives_an_interrupted_write(tmp_path: Path) -> None:
    log_file = tmp_path / "cost.jsonl"
    logger = CostLogger(log_file)
    settings = Settings(cost_log_path=log_file)
    gateway = TieredGateway(settings=settings, cost_logger=logger, dry_run=True)
    gateway.generate("first")
    with log_file.open("a", encoding="utf-8") as fh:
        fh.write('{"request_id": "cut o')
    assert [r.query for r in logger.read_all()] == ["first"]
    gateway.generate("second")
    assert [r.query for r in logger.read_all()] == ["first", "second"]
