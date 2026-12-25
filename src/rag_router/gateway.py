"""Unified 3-tier LLM gateway backed by LiteLLM + OpenRouter with automatic cost logging."""

from __future__ import annotations

import os
import time
from typing import Any

# Use LiteLLM's bundled cost map instead of blocking on a remote GitHub fetch at import time
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

import litellm

from rag_router.config import Settings
from rag_router.cost_logger import CostLogger
from rag_router.schemas import GenerationResult, ModelTier, RetrievalFeatures, TierSpec

# Silence verbose LiteLLM startup banners while keeping real errors intact
litellm.suppress_debug_info = True


class MissingAPIKeyError(RuntimeError):
    """Raised when live generation is requested without a configured API key."""


def _estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token) used only in dry-run mode."""
    return max(1, round(len(text) / 4.0))


class TieredGateway:
    """Single `generate(prompt, tier=...)` interface across Cheap, Mid, and Top models."""

    def __init__(
        self,
        settings: Settings | None = None,
        cost_logger: CostLogger | None = None,
        dry_run: bool = False,
    ) -> None:
        self.settings = settings or Settings()
        self.cost_logger = cost_logger or CostLogger(self.settings.cost_log_path)
        self.dry_run = dry_run

    def generate(
        self,
        prompt: str,
        *,
        tier: ModelTier = ModelTier.CHEAP,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        log_cost: bool = True,
        query_for_log: str = "",
        router_name: str = "manual",
        rag_latency_ms: float = 0.0,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> GenerationResult:
        """Send `prompt` to the specified `tier` and automatically log tokens, price, and latency."""
        spec = self.settings.tier_spec(tier)

        if self.dry_run:
            result = self._generate_dry_run(
                prompt=prompt,
                system_prompt=system_prompt,
                spec=spec,
            )
        else:
            result = self._generate_live(
                prompt=prompt,
                system_prompt=system_prompt,
                spec=spec,
                max_tokens=max_tokens,
                temperature=temperature,
            )

        if log_cost:
            self.cost_logger.log_generation(
                result,
                query=query_for_log or prompt[:200],
                router_name=router_name,
                rag_latency_ms=rag_latency_ms,
                retrieval_features=retrieval_features,
            )
        return result

    def _generate_live(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        spec: TierSpec,
        max_tokens: int | None,
        temperature: float | None,
    ) -> GenerationResult:
        is_openrouter = spec.model.startswith("openrouter/")
        if is_openrouter and not self.settings.has_valid_openrouter_key():
            raise MissingAPIKeyError(
                "OPENROUTER_API_KEY is not set. Add it to .env (see .env.example) "
                "or run with --dry-run to test the pipeline offline."
            )

        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        kwargs: dict[str, Any] = {
            "model": spec.model,
            "messages": messages,
            "max_tokens": max_tokens if max_tokens is not None else spec.max_tokens,
            "temperature": temperature if temperature is not None else spec.temperature,
        }
        if is_openrouter:
            api_key = (self.settings.openrouter_api_key or "").strip()
            os.environ["OPENROUTER_API_KEY"] = api_key
            kwargs["api_key"] = api_key
            kwargs["extra_headers"] = {
                "HTTP-Referer": self.settings.or_site_url,
                "X-Title": self.settings.or_app_name,
            }

        t0 = time.perf_counter()
        response = litellm.completion(**kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or _estimate_tokens(prompt))
        completion_tokens = int(
            getattr(usage, "completion_tokens", 0) or _estimate_tokens(text)
        )
        total_tokens = int(
            getattr(usage, "total_tokens", 0) or (prompt_tokens + completion_tokens)
        )

        prompt_cost, completion_cost, total_cost, cost_source = self._resolve_cost(
            response=response,
            spec=spec,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
        )

        return GenerationResult(
            tier=spec.tier,
            model=spec.model,
            text=text,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
            prompt_cost_usd=prompt_cost,
            completion_cost_usd=completion_cost,
            total_cost_usd=total_cost,
            latency_ms=latency_ms,
            dry_run=False,
            cost_source=cost_source,
        )

    @staticmethod
    def _resolve_cost(
        *,
        response: Any,
        spec: TierSpec,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> tuple[float, float, float, str]:
        """Resolve exact request cost using provider usage, LiteLLM map, or tier fallback table."""
        # 1. Check OpenRouter native cost field on usage if present
        usage = getattr(response, "usage", None)
        provider_cost = getattr(usage, "cost", None)
        if isinstance(provider_cost, (int, float)) and provider_cost > 0:
            p_cost, c_cost, table_total = spec.pricing.compute_cost(
                prompt_tokens, completion_tokens
            )
            if table_total > 0:
                scale = float(provider_cost) / table_total
                return p_cost * scale, c_cost * scale, float(provider_cost), "provider_usage"
            return 0.0, float(provider_cost), float(provider_cost), "provider_usage"

        # 2. Try LiteLLM's built-in cost registry
        try:
            litellm_total = float(litellm.completion_cost(completion_response=response))
            if litellm_total > 0:
                p_cost, c_cost, table_total = spec.pricing.compute_cost(
                    prompt_tokens, completion_tokens
                )
                if table_total > 0:
                    scale = litellm_total / table_total
                    return p_cost * scale, c_cost * scale, litellm_total, "litellm_registry"
                return 0.0, litellm_total, litellm_total, "litellm_registry"
        except (ValueError, TypeError, KeyError, AttributeError):
            # Model slug not in LiteLLM's static price map; fall back to TierPricing table
            litellm_total = 0.0

        # 3. Deterministic fallback to configured TierPricing table
        p_cost, c_cost, total = spec.pricing.compute_cost(prompt_tokens, completion_tokens)
        return p_cost, c_cost, total, "tier_table"

    @staticmethod
    def _generate_dry_run(
        *,
        prompt: str,
        system_prompt: str | None,
        spec: TierSpec,
    ) -> GenerationResult:
        """Offline simulation that exercises prompt assembly, token accounting, and tier pricing."""
        t0 = time.perf_counter()
        full_input = f"{system_prompt or ''}\n{prompt}"
        prompt_tokens = _estimate_tokens(full_input)

        # Keep simulated completion length consistent across tiers for apples-to-apples dry-run cost comparison
        simulated_output = (
            f"[DRY-RUN | tier={spec.tier.value} | model={spec.model}] "
            f"Simulated grounded response for prompt ({prompt_tokens} est. input tokens)."
        )
        completion_tokens = max(64, _estimate_tokens(simulated_output))
        prompt_cost, completion_cost, total_cost = spec.pricing.compute_cost(
            prompt_tokens, completion_tokens
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return GenerationResult(
            tier=spec.tier,
            model=spec.model,
            text=simulated_output,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=prompt_tokens + completion_tokens,
            prompt_cost_usd=prompt_cost,
            completion_cost_usd=completion_cost,
            total_cost_usd=total_cost,
            latency_ms=latency_ms,
            dry_run=True,
            cost_source="tier_table_dry_run",
        )
