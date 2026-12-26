"""Unified 3-tier LLM gateway backed by LiteLLM + Groq (or OpenRouter/Ollama) with cost logging."""

from __future__ import annotations

import importlib.util
import os
import time
from typing import Any

# Use LiteLLM's bundled cost map instead of blocking on a remote GitHub fetch at import time
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

from rag_router import groq_direct
from rag_router.config import Settings
from rag_router.cost_logger import CostLogger
from rag_router.schemas import GenerationResult, ModelTier, RetrievalFeatures, TierSpec


class MissingAPIKeyError(RuntimeError):
    """Raised when live generation is requested without a configured API key."""


class DailyQuotaExceededError(RuntimeError):
    """Raised when a provider's per-day quota is used up, so short backoff cannot help."""

    def __init__(self, model: str) -> None:
        super().__init__(f"Daily request or token quota used up for {model}.")
        self.model = model


def _is_daily_limit(exc: Exception) -> bool:
    """Tell Groq's per-day (RPD/TPD) 429s apart from per-minute (RPM/TPM) ones."""
    text = str(exc).lower()
    return "per day" in text or "(rpd)" in text or "(tpd)" in text


def can_call(model: str) -> bool:
    """Whether a client for `model` is installed. Without LiteLLM only Groq models work."""
    return model.startswith("groq/") or importlib.util.find_spec("litellm") is not None


def estimate_tokens(text: str) -> int:
    """Fast deterministic token approximation (~4 chars/token) for calls without usage data."""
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
        model: str | None = None,
        system_prompt: str | None = None,
        max_tokens: int | None = None,
        temperature: float | None = None,
        response_format: dict[str, Any] | None = None,
        log_cost: bool = True,
        query_for_log: str = "",
        router_name: str = "manual",
        rag_latency_ms: float = 0.0,
        cascade_step: int = 0,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> GenerationResult:
        """Send `prompt` to the specified `tier` and automatically log tokens, price, and latency.

        `model` calls the tier's model on another host, still at the tier's reference price.
        """
        spec = self.settings.tier_spec(tier)
        if model is not None:
            spec = spec.model_copy(update={"model": model})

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
                response_format=response_format,
            )

        if log_cost:
            self.cost_logger.log_generation(
                result,
                query=query_for_log or prompt[:200],
                router_name=router_name,
                rag_latency_ms=rag_latency_ms,
                cascade_step=cascade_step,
                retrieval_features=retrieval_features,
            )
        return result

    def _configure_provider_auth(self, model: str, kwargs: dict[str, Any]) -> None:
        """Validate and inject provider credentials for Groq, OpenRouter or Cerebras models."""
        if model.startswith("groq/"):
            if not self.settings.has_valid_groq_key():
                raise MissingAPIKeyError(
                    "GROQ_API_KEY is not set. Create a free key at https://console.groq.com/keys, "
                    "add it to .env (see .env.example), or run with --dry-run."
                )
            api_key = (self.settings.groq_api_key or "").strip()
            os.environ["GROQ_API_KEY"] = api_key
            kwargs["api_key"] = api_key
        elif model.startswith("openrouter/"):
            if not self.settings.has_valid_openrouter_key():
                raise MissingAPIKeyError(
                    "OPENROUTER_API_KEY is not set. Add it to .env (see .env.example) "
                    "or switch tier slugs to groq/... / run with --dry-run."
                )
            api_key = (self.settings.openrouter_api_key or "").strip()
            os.environ["OPENROUTER_API_KEY"] = api_key
            kwargs["api_key"] = api_key
            kwargs["extra_headers"] = {
                "HTTP-Referer": self.settings.or_site_url,
                "X-Title": self.settings.or_app_name,
            }
        elif model.startswith("cerebras/"):
            if not self.settings.has_valid_cerebras_key():
                raise MissingAPIKeyError(
                    "CEREBRAS_API_KEY is not set. Add it to .env (see .env.example)."
                )
            kwargs["api_key"] = (self.settings.cerebras_api_key or "").strip()

    def _call_with_rate_limit_retry(self, kwargs: dict[str, Any]) -> Any:
        """Call the model with exponential backoff on HTTP 429 rate limits (Groq free tier)."""
        # LiteLLM exceeds serverless size limits, so slim deployments call Groq directly
        if importlib.util.find_spec("litellm") is None and kwargs["model"].startswith("groq/"):
            complete = groq_direct.completion
        else:
            import litellm

            litellm.suppress_debug_info = True  # Silence startup banners, keep real errors
            complete = litellm.completion
        max_retries = max(0, self.settings.max_retries_on_rate_limit)
        base_delay = max(0.1, self.settings.rate_limit_base_delay_s)

        for attempt in range(max_retries + 1):
            try:
                return complete(**kwargs)
            except Exception as exc:
                if getattr(exc, "status_code", None) != 429:
                    raise
                if _is_daily_limit(exc):
                    raise DailyQuotaExceededError(str(kwargs["model"])) from exc
                if attempt >= max_retries:
                    raise
                sleep_s = base_delay * (2**attempt)
                time.sleep(sleep_s)

        raise RuntimeError("Unreachable retry state in TieredGateway._call_with_rate_limit_retry")

    def _generate_live(
        self,
        *,
        prompt: str,
        system_prompt: str | None,
        spec: TierSpec,
        max_tokens: int | None,
        temperature: float | None,
        response_format: dict[str, Any] | None = None,
    ) -> GenerationResult:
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
        if response_format is not None:
            kwargs["response_format"] = response_format
        self._configure_provider_auth(spec.model, kwargs)

        t0 = time.perf_counter()
        response = self._call_with_rate_limit_retry(kwargs)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        text = response.choices[0].message.content or ""
        usage = getattr(response, "usage", None)
        full_input = f"{system_prompt or ''}\n{prompt}"
        prompt_tokens = int(
            getattr(usage, "prompt_tokens", 0) or estimate_tokens(full_input)
        )
        completion_tokens = int(
            getattr(usage, "completion_tokens", 0) or estimate_tokens(text)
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
            finish_reason=getattr(response.choices[0], "finish_reason", None),
        )

    @staticmethod
    def _resolve_cost(
        *,
        response: Any,
        spec: TierSpec,
        prompt_tokens: int,
        completion_tokens: int,
    ) -> tuple[float, float, float, str]:
        """Resolve request cost using configured tier pricing, provider usage, or LiteLLM map."""
        # 1. Check native provider cost field on usage if present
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

        # 2. Use configured TierPricing table when set (ensures apples-to-apples tier comparisons
        # with CostLogger counterfactuals and avoids unprefixed response.model lookup mismatches)
        p_cost, c_cost, table_total = spec.pricing.compute_cost(prompt_tokens, completion_tokens)
        if table_total > 0:
            return p_cost, c_cost, table_total, "tier_table"

        # 3. Fallback to LiteLLM's built-in cost registry (passing explicit provider-prefixed model)
        import litellm

        try:
            litellm_total = float(
                litellm.completion_cost(completion_response=response, model=spec.model)
            )
            if litellm_total > 0:
                return 0.0, litellm_total, litellm_total, "litellm_registry"
        except (
            ValueError,
            TypeError,
            KeyError,
            AttributeError,
            litellm.exceptions.ModelNotMappedError,
        ):
            pass  # Unknown price: report the zero cost of the tier table

        return p_cost, c_cost, table_total, "tier_table"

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
        prompt_tokens = estimate_tokens(full_input)

        # Keep simulated completion length consistent across tiers for apples-to-apples dry-run cost comparison
        simulated_output = (
            f"[DRY-RUN | tier={spec.tier.value} | model={spec.model}] "
            f"Simulated grounded response for prompt ({prompt_tokens} est. input tokens)."
        )
        completion_tokens = max(64, estimate_tokens(simulated_output))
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
