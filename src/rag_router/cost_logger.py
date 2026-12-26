"""JSONL telemetry logger and cost-vs-baseline aggregator for every LLM request."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

from rag_router.schemas import (
    CostRecord,
    GenerationResult,
    ModelTier,
    RetrievalFeatures,
    TierPricing,
)


@dataclass
class TierAggregate:
    """Aggregated telemetry for a single model tier."""

    requests: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    total_latency_ms: float = 0.0

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / self.requests if self.requests else 0.0

    @property
    def avg_cost_usd(self) -> float:
        return self.total_cost_usd / self.requests if self.requests else 0.0


@dataclass
class CostSummary:
    """Overall cost, latency, and counterfactual savings summary across logged calls."""

    total_requests: int = 0
    total_tokens: int = 0
    actual_cost_usd: float = 0.0
    always_top_cost_usd: float = 0.0
    always_cheap_cost_usd: float = 0.0
    by_tier: dict[ModelTier, TierAggregate] = field(
        default_factory=lambda: {t: TierAggregate() for t in ModelTier}
    )

    @property
    def savings_vs_top_usd(self) -> float:
        """Negative when cascade retries cost more than calling the top tier once."""
        return self.always_top_cost_usd - self.actual_cost_usd

    @property
    def savings_vs_top_pct(self) -> float:
        if self.always_top_cost_usd <= 0:
            return 0.0
        return (self.savings_vs_top_usd / self.always_top_cost_usd) * 100.0


class CostLogger:
    """Append-only JSONL cost logger with counterfactual baseline comparison."""

    def __init__(self, log_path: Path | str) -> None:
        self.log_path = Path(log_path)

    def log_record(self, record: CostRecord) -> CostRecord:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(record.model_dump_json() + "\n")
        return record

    def log_generation(
        self,
        generation: GenerationResult,
        *,
        query: str = "",
        router_name: str = "manual",
        rag_latency_ms: float = 0.0,
        cascade_step: int = 0,
        retrieval_features: RetrievalFeatures | None = None,
    ) -> CostRecord:
        record = CostRecord(
            request_id=generation.request_id,
            router_name=router_name,
            query=query,
            tier=generation.tier,
            model=generation.model,
            prompt_tokens=generation.prompt_tokens,
            completion_tokens=generation.completion_tokens,
            total_tokens=generation.total_tokens,
            prompt_cost_usd=generation.prompt_cost_usd,
            completion_cost_usd=generation.completion_cost_usd,
            total_cost_usd=generation.total_cost_usd,
            llm_latency_ms=generation.latency_ms,
            rag_latency_ms=rag_latency_ms,
            total_latency_ms=generation.latency_ms + rag_latency_ms,
            dry_run=generation.dry_run,
            cost_source=generation.cost_source,
            cascade_step=cascade_step,
            retrieval_features=retrieval_features,
        )
        return self.log_record(record)

    def read_all(self, *, include_dry_run: bool = True) -> list[CostRecord]:
        if not self.log_path.exists():
            return []
        records: list[CostRecord] = []
        with self.log_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if not raw:
                    continue
                rec = CostRecord.model_validate_json(raw)
                if not include_dry_run and rec.dry_run:
                    continue
                records.append(rec)
        return records

    def summarize(
        self,
        *,
        top_pricing: TierPricing,
        cheap_pricing: TierPricing,
        include_dry_run: bool = True,
    ) -> CostSummary:
        """Aggregate actual spend and compare against 'always-top' and 'always-cheap' baselines."""
        records = self.read_all(include_dry_run=include_dry_run)
        summary = CostSummary()
        for rec in records:
            summary.total_requests += 1
            summary.total_tokens += rec.total_tokens
            summary.actual_cost_usd += rec.total_cost_usd

            # A cascade retry is extra spend on a question whose baseline is already counted
            baseline = rec.cascade_step == 0
            _, _, top_cost = top_pricing.compute_cost(rec.prompt_tokens, rec.completion_tokens)
            _, _, cheap_cost = cheap_pricing.compute_cost(rec.prompt_tokens, rec.completion_tokens)
            summary.always_top_cost_usd += top_cost if baseline else 0.0
            summary.always_cheap_cost_usd += cheap_cost if baseline else 0.0

            agg = summary.by_tier[rec.tier]
            agg.requests += 1
            agg.prompt_tokens += rec.prompt_tokens
            agg.completion_tokens += rec.completion_tokens
            agg.total_tokens += rec.total_tokens
            agg.total_cost_usd += rec.total_cost_usd
            agg.total_latency_ms += rec.total_latency_ms
        return summary
