"""Resumable labeling: retrieve once, answer with all tiers, score, and assign oracle tiers.

Each completion and judgment is appended to a JSONL cache as soon as it exists. A rerun reuses
every cached row whose model and prompt are unchanged, so interruptions never cost quota twice.
"""

from __future__ import annotations

import hashlib
import re
import time
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import litellm
import openai

from rag_router.dataset.schemas import BenchmarkItem, QueryKind
from rag_router.dataset.split import interleaved_order, stable_hash
from rag_router.gateway import DailyQuotaExceededError, estimate_tokens
from rag_router.jsonl import append_jsonl, read_jsonl, write_jsonl
from rag_router.labeling.checks import rule_score
from rag_router.labeling.judge import (
    JUDGE_SYSTEM_PROMPT,
    JudgeParseError,
    build_judge_prompt,
    parse_judge_reply,
)
from rag_router.labeling.oracle import make_label
from rag_router.labeling.schemas import (
    CompletionRecord,
    Judgment,
    OracleLabel,
    RetrievalRecord,
)
from rag_router.rag.pipeline import RAGPipeline
from rag_router.rag.prompts import RAG_SYSTEM_PROMPT, format_rag_prompt
from rag_router.schemas import GenerationResult, ModelTier, RetrievalResult

EXPECTED_COMPLETION_TOKENS = 500
JUDGE_ATTEMPTS = 2

# Pass probability per (kind, tier) for dry runs only. Invented to exercise the pipeline offline.
_SIMULATED_PASS_RATE: dict[QueryKind, tuple[float, float, float]] = {
    QueryKind.CHITCHAT: (0.98, 0.98, 0.98),
    QueryKind.FAQ: (0.92, 0.95, 0.97),
    QueryKind.SINGLE_DOC: (0.55, 0.80, 0.92),
    QueryKind.MULTI_DOC: (0.20, 0.50, 0.85),
    QueryKind.REASONING: (0.30, 0.50, 0.80),
    QueryKind.HOTPOT: (0.35, 0.55, 0.75),
    QueryKind.UNANSWERABLE: (0.60, 0.80, 0.95),
}


def text_hash(*parts: str) -> str:
    return hashlib.sha256("\x1f".join(parts).encode("utf-8")).hexdigest()[:16]


class TokenPacer:
    """Per-model sliding-window pacing under tokens-per-minute and request limits.

    `overrides` gives (tokens, requests) per minute for models with their own limits, where None
    requests means no request limit.
    """

    def __init__(
        self,
        tokens_per_minute: int,
        *,
        overrides: dict[str, tuple[int, int | None]] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self.limit = tokens_per_minute
        self._overrides = overrides or {}
        self._clock = clock
        self._sleep = sleep
        self._used: dict[str, deque[tuple[float, int]]] = {}

    def delay(self, model: str, estimated_tokens: int) -> float:
        """Seconds until the oldest call leaves the window, or 0 if there is room now."""
        window, now = self._used.setdefault(model, deque()), self._clock()
        while window and now - window[0][0] >= 60.0:
            window.popleft()
        tokens, requests = self._overrides.get(model, (self.limit, None))
        has_room = sum(n for _, n in window) + estimated_tokens <= tokens and (
            requests is None or len(window) < requests
        )
        return 0.0 if not window or has_room else 60.0 - (now - window[0][0]) + 0.05

    def wait(self, model: str, estimated_tokens: int) -> None:
        while (seconds := self.delay(model, estimated_tokens)) > 0:
            self._sleep(seconds)

    def record(self, model: str, tokens: int) -> None:
        self._used.setdefault(model, deque()).append((self._clock(), tokens))


@dataclass
class LabelingReport:
    """What one run did and what is still outstanding."""

    total: int = 0
    labeled: int = 0
    new_completions: int = 0
    judge_calls: int = 0
    judge_failures: list[str] = field(default_factory=list)
    exhausted_models: set[str] = field(default_factory=set)
    interrupted_by: str | None = None

    @property
    def complete(self) -> bool:
        return self.labeled == self.total


class LabelingRunner:
    def __init__(
        self,
        pipeline: RAGPipeline,
        run_dir: Path,
        *,
        index_key: str,
        pacer: TokenPacer | None = None,
        progress: Callable[[str], None] = lambda message: None,
    ) -> None:
        self.pipeline = pipeline
        self.gateway = pipeline.gateway
        self.run_dir = run_dir
        self.index_key = index_key
        settings = pipeline.settings
        self.models = {tier: settings.labeling_models(tier) for tier in ModelTier}
        self.judge_models = settings.judge_models()
        self.use_extra_host = settings.has_valid_cerebras_key()
        extra_limits = (
            settings.label_extra_tokens_per_minute,
            settings.label_extra_requests_per_minute,
        )
        limits: dict[str, tuple[int, int | None]] = {
            m: extra_limits for models in self.models.values() for m in models[1:]
        }
        if not any(self.judge_models[0] in models for models in self.models.values()):
            limits[self.judge_models[0]] = (
                settings.judge_tokens_per_minute or settings.tier_tokens_per_minute,
                settings.judge_requests_per_minute,
            )
        self.pacer = pacer or TokenPacer(settings.tier_tokens_per_minute, overrides=limits)
        self.progress = progress

        self.retrievals_path = run_dir / "retrievals.jsonl"
        self.completions_path = run_dir / "completions.jsonl"
        self.judgments_path = run_dir / "judgments.jsonl"
        self.labels_path = run_dir / "labels.jsonl"

        self._retrievals = {
            (r.query_id, r.index_key): r.retrieval
            for r in read_jsonl(self.retrievals_path, RetrievalRecord, skip_partial_tail=True)
        }
        self._completions = {
            (c.query_id, c.tier, c.generation.model, c.prompt_hash): c
            for c in read_jsonl(self.completions_path, CompletionRecord, skip_partial_tail=True)
        }
        self._judgments = {
            (j.query_id, j.tier, j.answer_hash, j.judge_model): j
            for j in read_jsonl(self.judgments_path, Judgment, skip_partial_tail=True)
        }

    # -- stages ---------------------------------------------------------------------------------

    def _retrieve(self, item: BenchmarkItem) -> RetrievalResult:
        key = (item.query_id, self.index_key)
        cached = self._retrievals.get(key)
        if cached is None or cached.query != item.query:
            cached = self.pipeline.retrieve(item.query)
            self._retrievals[key] = cached
            append_jsonl(
                self.retrievals_path,
                RetrievalRecord(
                    query_id=item.query_id, index_key=self.index_key, retrieval=cached
                ),
            )
        return cached

    def _call(
        self,
        prompt: str,
        *,
        tier: ModelTier,
        hosts: list[str],
        system_prompt: str,
        item: BenchmarkItem,
        router_name: str,
        report: LabelingReport,
        **kwargs: object,
    ) -> GenerationResult | None:
        """Paced call on whichever host is free soonest; None when none has quota left."""
        estimate = estimate_tokens(system_prompt + prompt) + EXPECTED_COMPLETION_TOKENS
        # Without a key, saved answers from the extra host still count but it gets no new calls
        usable = hosts if self.use_extra_host else hosts[:1]
        while free := [m for m in usable if m not in report.exhausted_models]:
            model = free[0]
            if not self.gateway.dry_run:
                model = min(free, key=lambda m: self.pacer.delay(m, estimate))
                self.pacer.wait(model, estimate)
            try:
                result = self.gateway.generate(
                    prompt,
                    tier=tier,
                    model=model,
                    system_prompt=system_prompt,
                    query_for_log=item.query,
                    router_name=router_name,
                    **kwargs,  # type: ignore[arg-type]
                )
            except DailyQuotaExceededError:
                report.exhausted_models.add(model)
                self.progress(f"Daily quota used up for {model}; skipping it for now.")
                continue
            except litellm.RateLimitError as exc:
                # Backoff did not clear it, so rest this model and let the others carry on
                report.exhausted_models.add(model)
                limit = re.search(r"\b(?:requests|tokens) per \w+(?: \(\w+\))?", str(exc))
                detail = limit.group(0) if limit else "unspecified limit"
                self.progress(f"Still rate limited on {model} ({detail}); skipping it for now.")
                continue
            except openai.BadRequestError:
                raise
            except openai.APIError as exc:
                if model == hosts[0]:
                    raise
                # Spent credits or a bad key on the extra host must not stop the main one
                report.exhausted_models.add(model)
                self.progress(f"{model} failed ({type(exc).__name__}); skipping it for now.")
                continue
            self.pacer.record(model, result.total_tokens)
            return result
        return None

    def _cut_off_by_old_limit(self, record: CompletionRecord) -> bool:
        """True for an answer truncated by a smaller output limit than the current one."""
        gen = record.generation
        limit = self.pipeline.settings.tier_spec(record.tier).max_tokens
        return gen.finish_reason == "length" and gen.completion_tokens < limit

    def _complete(
        self,
        item: BenchmarkItem,
        retrieval: RetrievalResult,
        tier: ModelTier,
        report: LabelingReport,
    ) -> CompletionRecord | None:
        prompt = format_rag_prompt(item.query, retrieval.chunks)
        prompt_hash = text_hash(RAG_SYSTEM_PROMPT, prompt)
        for model in self.models[tier]:
            cached = self._completions.get((item.query_id, tier, model, prompt_hash))
            if cached is not None and not self._cut_off_by_old_limit(cached):
                return cached
        generation = self._call(
            prompt,
            tier=tier,
            hosts=self.models[tier],
            system_prompt=RAG_SYSTEM_PROMPT,
            item=item,
            router_name="oracle-labeling",
            report=report,
            retrieval_features=retrieval.features,
        )
        if generation is None:
            return None
        record = CompletionRecord(
            query_id=item.query_id, tier=tier, prompt_hash=prompt_hash, generation=generation
        )
        self._completions[(item.query_id, tier, generation.model, prompt_hash)] = record
        append_jsonl(self.completions_path, record)
        report.new_completions += 1
        return record

    def _save_judgment(self, judgment: Judgment) -> None:
        key = (judgment.query_id, judgment.tier, judgment.answer_hash, judgment.judge_model)
        self._judgments[key] = judgment
        append_jsonl(self.judgments_path, judgment)

    def _cached_judgment(
        self, item: BenchmarkItem, tier: ModelTier, answer_hash: str
    ) -> Judgment | None:
        """A saved verdict by the current judge, so that changing it never mixes two judges."""
        for model in self.judge_models:
            if found := self._judgments.get((item.query_id, tier, answer_hash, model)):
                return found
        return None

    def _judge(
        self,
        item: BenchmarkItem,
        retrieval: RetrievalResult,
        completions: dict[ModelTier, CompletionRecord],
        report: LabelingReport,
    ) -> dict[ModelTier, Judgment] | None:
        """Rules first, then a single blind LLM call for whatever the rules left undecided."""
        judgments: dict[ModelTier, Judgment] = {}
        undecided: dict[ModelTier, str] = {}
        hashes = {
            tier: text_hash(JUDGE_SYSTEM_PROMPT, item.reference_answer, c.generation.text)
            for tier, c in completions.items()
        }
        for tier, completion in completions.items():
            answer = completion.generation.text
            base = {"query_id": item.query_id, "tier": tier, "answer_hash": hashes[tier]}
            if completion.generation.dry_run:
                roll = (stable_hash("dry-run", item.query_id) % 10_000) / 10_000
                score = float(roll < _SIMULATED_PASS_RATE[item.kind][tier.rank])
                judgments[tier] = Judgment(
                    **base, method="simulated", correctness=score, faithfulness=1.0
                )
            elif (ruled := rule_score(item, answer)) is not None:
                # Rules are free, so they are re-applied on every run rather than cached
                judgments[tier] = Judgment(
                    **base, method="rule", correctness=ruled[0], faithfulness=1.0, reason=ruled[1]
                )
            elif cached := self._cached_judgment(item, tier, hashes[tier]):
                judgments[tier] = cached
            else:
                undecided[tier] = answer
        if not undecided:
            return judgments

        prompt, ids = build_judge_prompt(item, retrieval, undecided)
        for _ in range(JUDGE_ATTEMPTS):
            try:
                reply = self._call(
                    prompt,
                    tier=ModelTier.TOP,  # Only sets the reference price in the cost log
                    hosts=self.judge_models,
                    system_prompt=JUDGE_SYSTEM_PROMPT,
                    item=item,
                    router_name="oracle-judge",
                    report=report,
                    max_tokens=self.pipeline.settings.judge_max_tokens,
                    temperature=0.0,
                    response_format={"type": "json_object"},
                )
            except openai.BadRequestError:  # Groq rejects a reply that is not valid JSON
                report.judge_calls += 1
                continue
            if reply is None:
                return None
            report.judge_calls += 1
            try:
                scores = parse_judge_reply(reply.text, ids)
            except JudgeParseError:
                continue
            for tier, score in scores.items():
                judgments[tier] = Judgment(
                    query_id=item.query_id,
                    tier=tier,
                    answer_hash=hashes[tier],
                    method="judge",
                    correctness=score.correctness,
                    faithfulness=score.faithfulness,
                    reason=score.reason,
                    judge_model=reply.model,
                )
                self._save_judgment(judgments[tier])
            return judgments
        report.judge_failures.append(item.query_id)
        return None

    # -- entry point ----------------------------------------------------------------------------

    def run(
        self,
        items: list[BenchmarkItem],
        *,
        limit: int | None = None,
        kinds: set[QueryKind] | None = None,
    ) -> LabelingReport:
        """Label up to `limit` queries in balanced order; safe to call repeatedly."""
        wanted = [item for item in items if kinds is None or item.kind in kinds]
        selected = interleaved_order(wanted)[:limit]
        report = LabelingReport(total=len(selected))
        labels: list[OracleLabel] = []
        for pos, item in enumerate(selected, start=1):
            try:
                retrieval = self._retrieve(item)
                completions = {
                    tier: record
                    for tier in ModelTier
                    if (record := self._complete(item, retrieval, tier, report)) is not None
                }
                if len(completions) < len(ModelTier):
                    continue
                judgments = self._judge(item, retrieval, completions, report)
            except openai.APIError as exc:  # LiteLLM errors subclass the OpenAI ones
                report.interrupted_by = type(exc).__name__
                break
            if judgments is None:
                continue
            labels.append(make_label(item, retrieval, completions, judgments))
            self.progress(
                f"[{pos}/{len(selected)}] {item.query_id}: {labels[-1].oracle_tier.value}"
            )
        report.labeled = len(labels)
        # A smaller --limit must not discard labels that an earlier, larger run produced
        selected_ids = {item.query_id for item in selected}
        known_ids = {item.query_id for item in items}
        kept = [
            label
            for label in read_jsonl(self.labels_path, OracleLabel)
            if label.query_id in known_ids - selected_ids
        ]
        write_jsonl(self.labels_path, [*labels, *kept])
        return report
