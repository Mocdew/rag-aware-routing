"""Unit tests for TieredGateway, pricing math, and CostLogger baseline comparisons."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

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
    settings = Settings(cost_log_path=log_file, openrouter_api_key=None)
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
    assert summary.savings_vs_top_pct > 50.0


def test_live_mode_raises_without_openrouter_key(tmp_path: Path) -> None:
    settings = Settings(cost_log_path=tmp_path / "cost.jsonl", openrouter_api_key="")
    gateway = TieredGateway(settings=settings, dry_run=False)
    with pytest.raises(MissingAPIKeyError):
        gateway.generate("Hello!", tier=ModelTier.CHEAP)


def test_live_mode_calls_litellm_and_logs_cost(tmp_path: Path) -> None:
    log_file = tmp_path / "live_cost.jsonl"
    settings = Settings(
        cost_log_path=log_file,
        openrouter_api_key="sk-or-v1-test-valid-key",
    )
    gateway = TieredGateway(settings=settings, dry_run=False)

    fake_response = SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content="Pro plan allows 600 RPM [limits-02]."))],
        usage=SimpleNamespace(prompt_tokens=200, completion_tokens=40, total_tokens=240, cost=None),
    )

    with patch("rag_router.gateway.litellm.completion", return_value=fake_response) as mock_comp:
        result = gateway.generate(
            "What is the Pro plan RPM?",
            tier=ModelTier.MID,
            system_prompt="Answer concisely.",
        )

    mock_comp.assert_called_once()
    call_kwargs = mock_comp.call_args.kwargs
    assert call_kwargs["model"] == settings.tier_mid_model
    assert result.prompt_tokens == 200
    assert result.completion_tokens == 40
    assert result.total_cost_usd > 0
    assert len(gateway.cost_logger.read_all()) == 1
