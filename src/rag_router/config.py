"""Application settings and model tier definitions loaded from environment / .env."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

from rag_router.schemas import ModelTier, TierPricing, TierSpec


class Settings(BaseSettings):
    """Centralized configuration for OpenRouter, model tiers, RAG index, and cost logs."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # OpenRouter credentials & attribution
    openrouter_api_key: str | None = None
    or_site_url: str = "https://github.com/rag-aware-routing"
    or_app_name: str = "rag-aware-routing"

    # Model slugs (LiteLLM format)
    # Note: Qwen3.5-9B is OpenRouter's small hosted Qwen tier; swap to ollama/qwen3:4b for local Ollama.
    tier_cheap_model: str = "openrouter/qwen/qwen3.5-9b"
    tier_mid_model: str = "openrouter/anthropic/claude-haiku-5.5"
    tier_top_model: str = "openrouter/anthropic/claude-sonnet-5.6"

    # Fallback per-1M-token USD pricing (verified against OpenRouter /api/v1/models)
    tier_cheap_input_usd_per_1m: float = 0.085
    tier_cheap_output_usd_per_1m: float = 0.125

    tier_mid_input_usd_per_1m: float = 0.10
    tier_mid_output_usd_per_1m: float = 0.50

    tier_top_input_usd_per_1m: float = 2.00
    tier_top_output_usd_per_1m: float = 10.00

    # Generation defaults
    default_max_tokens: int = 768
    default_temperature: float = 0.1

    # RAG & embedding settings
    embedding_backend: Literal["fastembed", "openrouter", "tfidf"] = "fastembed"
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    default_top_k: int = 5
    chunk_size_chars: int = 700
    chunk_overlap_chars: int = 120

    # Storage paths
    cost_log_path: Path = Path("logs/cost_log.jsonl")
    vector_index_dir: Path = Path("data/index")
    corpus_path: Path = Path("data/sample_corpus/corpus.jsonl")

    def has_valid_openrouter_key(self) -> bool:
        key = (self.openrouter_api_key or "").strip()
        return bool(key) and key != "sk-or-v1-your-key-here"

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
