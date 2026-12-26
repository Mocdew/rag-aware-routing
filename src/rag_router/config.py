"""Application settings and model tier definitions loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal, get_args

from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_router.schemas import ModelTier, TierPricing, TierSpec

EmbeddingBackend = Literal["fastembed", "openrouter", "tfidf"]
EMBEDDING_BACKENDS: tuple[EmbeddingBackend, ...] = get_args(EmbeddingBackend)


def _bare_name(model: str) -> str:
    """Model name without its host or a variant suffix such as `:free`."""
    return model.split("/")[-1].split(":")[0].lower()


class Settings(BaseSettings):
    """Centralized configuration for Groq / LiteLLM providers, model tiers, RAG index, and logs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Primary provider: Groq (free developer tier supported — https://console.groq.com/keys)
    groq_api_key: str | None = None

    # Optional secondary provider: OpenRouter
    openrouter_api_key: str | None = None
    or_site_url: str = "https://github.com/rag-aware-routing"
    or_app_name: str = "rag-aware-routing"

    # Optional second host for the TOP model, used only by `rag-router label` to add daily quota
    cerebras_api_key: str | None = None
    label_top_extra_model: str = "cerebras/gpt-oss-120b"  # Must be the same model as TOP
    label_extra_tokens_per_minute: int = 30_000  # Cerebras free trial limits
    label_extra_requests_per_minute: int = 5

    # Model that grades answers in `rag-router label` (LiteLLM format). Live labeling needs it set.
    # Choose one that is not a tier model, because a tested model also grades its own answers.
    judge_model: str | None = None
    judge_max_tokens: int = 1536  # Raise this for judges that spend a lot on hidden reasoning
    judge_tokens_per_minute: int | None = None  # Defaults to tier_tokens_per_minute
    judge_requests_per_minute: int | None = None  # Defaults to no limit

    # Model slugs (LiteLLM format) — ordered strictly by capability (20B MoE -> 27B Dense -> 120B Flagship)
    tier_cheap_model: str = "groq/openai/gpt-oss-20b"
    tier_mid_model: str = "groq/qwen/qwen3.8-27b"
    tier_top_model: str = "groq/openai/gpt-oss-120b"

    # Per-1M-token USD monotonic reference pricing (used to quantify routing cost savings vs Always-TOP)
    tier_cheap_input_usd_per_1m: float = 0.08
    tier_cheap_output_usd_per_1m: float = 0.30

    tier_mid_input_usd_per_1m: float = 0.30
    tier_mid_output_usd_per_1m: float = 1.00

    tier_top_input_usd_per_1m: float = 1.00
    tier_top_output_usd_per_1m: float = 4.00

    # Generation & Groq free-tier rate-limit resilience defaults
    default_max_tokens: int = 2048  # gpt-oss models spend part of this on hidden reasoning
    default_temperature: float = 0.1
    max_retries_on_rate_limit: int = 4
    rate_limit_base_delay_s: float = 2.0
    tier_tokens_per_minute: int = 8000  # Groq free-tier TPM per model; paces the labeling runner

    # RAG & embedding settings (FastEmbed runs 100% locally via ONNX — zero API cost)
    embedding_backend: EmbeddingBackend = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    default_top_k: int = 8
    chunk_size_chars: int = 700
    chunk_overlap_chars: int = 120

    # Public servers: caps on live model calls per hour (0 = no cap) and who can read /api/logs
    live_calls_per_visitor_per_hour: int = 0
    live_calls_per_hour: int = 0
    expose_logs: bool = True

    # Storage paths
    cost_log_path: Path = Path("logs/cost_log.jsonl")
    vector_index_dir: Path = Path("data/index")
    corpus_path: Path = Path("data/sample_corpus/corpus.jsonl")
    models_dir: Path = Path("data/models")  # Trained routers v2 and v3, used by the HTTP API

    def has_valid_groq_key(self) -> bool:
        key = (self.groq_api_key or "").strip()
        return bool(key) and key != "gsk_your_key_here"

    def has_valid_openrouter_key(self) -> bool:
        key = (self.openrouter_api_key or "").strip()
        return bool(key) and key != "sk-or-v1-your-key-here"

    def has_valid_cerebras_key(self) -> bool:
        key = (self.cerebras_api_key or "").strip()
        return bool(key) and key != "csk-your-key-here"

    def has_key_for(self, model: str) -> bool:
        """Whether `model` can be called; hosts without a known key, such as Ollama, need none."""
        if model.startswith("groq/"):
            return self.has_valid_groq_key()
        if model.startswith("openrouter/"):
            return self.has_valid_openrouter_key()
        if model.startswith("cerebras/"):
            return self.has_valid_cerebras_key()
        return True

    def labeling_models(self, tier: ModelTier) -> list[str]:
        """Hosts whose answers count for a tier while labeling, the tier's own model first."""
        main, extra = self.tier_spec(tier).model, self.label_top_extra_model
        if tier is not ModelTier.TOP:
            return [main]
        if extra.split("/")[-1] == main.split("/")[-1]:
            return [main, extra]
        if self.has_valid_cerebras_key():
            raise ValueError(
                f"LABEL_TOP_EXTRA_MODEL ({extra}) must be the same model as TIER_TOP_MODEL "
                f"({main}), or labels would mix two models."
            )
        return [main]

    def judge_models(self) -> list[str]:
        """Hosts whose verdicts count while labeling; the TOP tier's when no judge is set."""
        top = self.labeling_models(ModelTier.TOP)
        judge = (self.judge_model or "").strip()
        return top if not judge or judge in top else [judge]

    def judge_is_tested(self) -> bool:
        """Whether the judge also writes answers, on this host or another one."""
        tested = {_bare_name(spec.model) for spec in self.all_tiers().values()}
        return any(_bare_name(model) in tested for model in self.judge_models())

    def tier_spec(self, tier: ModelTier) -> TierSpec:
        """Return model and pricing configuration for the requested tier."""
        specs: dict[ModelTier, TierSpec] = {
            ModelTier.CHEAP: TierSpec(
                tier=ModelTier.CHEAP,
                model=self.tier_cheap_model,
                pricing=TierPricing(
                    input_usd_per_1m=self.tier_cheap_input_usd_per_1m,
                    output_usd_per_1m=self.tier_cheap_output_usd_per_1m,
                ),
                max_tokens=self.default_max_tokens,
                temperature=self.default_temperature,
            ),
            ModelTier.MID: TierSpec(
                tier=ModelTier.MID,
                model=self.tier_mid_model,
                pricing=TierPricing(
                    input_usd_per_1m=self.tier_mid_input_usd_per_1m,
                    output_usd_per_1m=self.tier_mid_output_usd_per_1m,
                ),
                max_tokens=self.default_max_tokens,
                temperature=self.default_temperature,
            ),
            ModelTier.TOP: TierSpec(
                tier=ModelTier.TOP,
                model=self.tier_top_model,
                pricing=TierPricing(
                    input_usd_per_1m=self.tier_top_input_usd_per_1m,
                    output_usd_per_1m=self.tier_top_output_usd_per_1m,
                ),
                max_tokens=self.default_max_tokens,
                temperature=self.default_temperature,
            ),
        }
        return specs[tier]

    def all_tiers(self) -> dict[ModelTier, TierSpec]:
        return {tier: self.tier_spec(tier) for tier in ModelTier}
