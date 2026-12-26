"""Answer checks, judge parsing, oracle assignment and the resumable runner."""

from __future__ import annotations

import json
import re
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import litellm
import pytest

from rag_router.config import Settings
from rag_router.dataset.build import parse_nexus_queries
from rag_router.dataset.schemas import BenchmarkItem, QueryKind
from rag_router.gateway import DailyQuotaExceededError, TieredGateway
from rag_router.jsonl import read_jsonl
from rag_router.labeling.checks import (
    cited_doc_ids,
    contains_fact,
    is_abstention,
    rule_score,
    token_f1,
)
from rag_router.labeling.judge import JudgeParseError, blind_order, parse_judge_reply
from rag_router.labeling.oracle import assign_oracle_tier
from rag_router.labeling.runner import LabelingReport, LabelingRunner, TokenPacer
from rag_router.labeling.schemas import Judgment, OracleLabel, TierOutcome
from rag_router.rag.pipeline import RAGPipeline
from rag_router.schemas import ModelTier

REPO = Path(__file__).resolve().parents[1]
SOURCE = """@limits-02
E|1|How many requests per minute does the Starter plan allow?|60 requests per minute.|60
M|1|How much higher is Enterprise than Pro?|5 times.
@x
U|Who is the chief executive?|Not documented.
C|Hi there!|A greeting.
"""
FAQ, MEDIUM, UNANSWERABLE, CHAT = parse_nexus_queries(SOURCE)


def _hotpot(answer: str) -> BenchmarkItem:
    return FAQ.model_copy(
        update={
            "kind": QueryKind.HOTPOT,
            "reference_answer": answer,
            "required_facts": [[answer]],
        }
    )


@pytest.mark.parametrize(
    ("answer", "fact", "expected"),
    [
        ("Starter allows **60** RPM.", "60", True),
        ("It allows 600 requests.", "60", False),
        ("See [doc-60].", "60", False),
        ("A 1.5% markup", "1", False),
        ("Up to 10,000 calls", "10000", True),
        ("The Dead\u2011Letter Queue keeps 14\u00a0days", "14 days", True),
    ],
)
def test_contains_fact(answer: str, fact: str, expected: bool) -> None:
    assert contains_fact(answer, fact) is expected


@pytest.mark.parametrize(
    ("item", "answer", "score"),
    [
        (FAQ, "Starter allows 60 RPM [limits-02].", 1.0),
        (FAQ, "The context does not mention the Starter plan.", 0.0),
        (FAQ, "It is limited [limits-02], but the context does not state the number.", None),
        (FAQ, "It allows 90 requests.", None),
        (FAQ, "", 0.0),
        (MEDIUM, "Enterprise is 5 times higher.", None),
        (UNANSWERABLE, "The provided context does not contain this information.", 1.0),
        (UNANSWERABLE, "It isn't stated. However, it is probably Jane Doe.", None),
        (UNANSWERABLE, "The chief executive is Jane Doe.", None),
        (CHAT, "Hello! How can I help?", 1.0),
        (CHAT, "The context does not contain an answer.", None),
        (_hotpot("yes"), "Yes, both were American.", 1.0),
        (_hotpot("yes"), "No, only one was.", None),
        (_hotpot("yes"), "Yes, the first was, but the second was not.", None),
        (_hotpot("no"), "No, only one was American.", None),
        (_hotpot("no"), "No, they were not.", 1.0),
        # Saved v1 answer that the old rule failed for opening with "Yes"
        (_hotpot("no"), "Yes, Skin Yard was from the U.S., but Ostava was not.", None),
        (_hotpot("yes"), "Both were American.", None),
    ],
)
def test_rule_score(item: BenchmarkItem, answer: str, score: float | None) -> None:
    result = rule_score(item, answer)
    assert (result[0] if result else None) == score


def test_citations_abstention_and_f1() -> None:
    assert cited_doc_ids("A [a-1 | Title | score=0.9], B [b-2, c-3] and 【d-4】") == {
        "a-1",
        "b-2",
        "c-3",
        "d-4",
    }
    assert is_abstention("There is no information about that.")
    assert not is_abstention("Starter allows 60 requests per minute.")
    assert token_f1("The Owner [roles-17]", "owner") == 1.0
    assert token_f1("nothing alike", "owner") == 0.0


def _outcome(quality: float) -> TierOutcome:
    return TierOutcome(
        quality=quality,
        passed=quality >= 0.8,
        method="rule",
        cost_usd=0.001,
        latency_ms=1.0,
        has_valid_citation=True,
        truncated=False,
        token_f1=0.5,
    )


@pytest.mark.parametrize(
    ("qualities", "expected"),
    [
        ((0.9, 1.0, 1.0), (ModelTier.CHEAP, True)),
        ((0.5, 0.8, 1.0), (ModelTier.MID, True)),
        ((0.2, 0.5, 0.5), (ModelTier.MID, False)),
        ((0.0, 0.0, 0.0), (ModelTier.CHEAP, False)),
    ],
)
def test_oracle_tier(qualities: tuple[float, ...], expected: tuple[ModelTier, bool]) -> None:
    outcomes = {t: _outcome(q) for t, q in zip(ModelTier, qualities, strict=True)}
    assert assign_oracle_tier(outcomes) == expected


def test_judge_reply_parsing_and_blind_order() -> None:
    ids = {"A": ModelTier.TOP, "B": ModelTier.CHEAP}
    row = {"reason": "ok", "correctness": 1, "faithfulness": 0.5}
    reply = json.dumps({"answers": [{"id": "A", **row}, {"id": "B", **row}]})
    assert parse_judge_reply(f"```json\n{reply}\n```", ids)[ModelTier.TOP].faithfulness == 0.5
    with pytest.raises(JudgeParseError):
        parse_judge_reply(json.dumps({"answers": [{"id": "A", **row}]}), ids)
    with pytest.raises(JudgeParseError):
        parse_judge_reply("no json", ids)

    orders = {tuple(blind_order(f"q{i}", list(ModelTier))) for i in range(40)}
    assert len(orders) == 6
    assert blind_order("q1", list(ModelTier)) == blind_order("q1", list(ModelTier))


def test_token_pacer_waits_only_when_the_window_is_full() -> None:
    now = [0.0]
    slept: list[float] = []

    def sleep(seconds: float) -> None:
        slept.append(seconds)
        now[0] += seconds

    pacer = TokenPacer(1000, clock=lambda: now[0], sleep=sleep)
    pacer.wait("m", 5000)  # an oversized request on an empty window must not hang
    pacer.record("m", 700)
    pacer.wait("m", 200)
    pacer.wait("other", 900)
    assert not slept
    pacer.wait("m", 600)
    assert sum(slept) == pytest.approx(60.0, abs=0.1)


def test_token_pacer_applies_a_models_own_request_limit() -> None:
    pacer = TokenPacer(100, overrides={"extra": (1000, 2)}, clock=lambda: 0.0)
    pacer.record("extra", 10)
    pacer.record("main", 90)
    assert pacer.delay("extra", 500) == 0.0
    assert pacer.delay("main", 50) > 0
    pacer.record("extra", 10)
    assert pacer.delay("extra", 1) > 0


def _rate_limit(message: str) -> litellm.RateLimitError:
    return litellm.RateLimitError(message=message, llm_provider="groq", model="m")


def test_daily_quota_is_not_retried(tmp_path: Path) -> None:
    settings = Settings(cost_log_path=tmp_path / "c.jsonl", groq_api_key="gsk_test")
    error = _rate_limit("Rate limit reached on requests per day (RPD): Limit 100")
    with (
        patch("litellm.completion", side_effect=error) as call,
        patch("rag_router.gateway.time.sleep") as sleep,
        pytest.raises(DailyQuotaExceededError),
    ):
        TieredGateway(settings=settings).generate("Hi", tier=ModelTier.TOP)
    assert call.call_count == 1
    sleep.assert_not_called()


def test_cut_off_answers_are_retried_once_the_limit_is_raised(
    pipeline: RAGPipeline, tmp_path: Path
) -> None:
    pipeline.settings.default_max_tokens = 20
    fake = FakeGroq(finish_reason="length")

    def run() -> LabelingReport:
        return LabelingRunner(pipeline, tmp_path / "r", index_key="k").run([FAQ])

    with patch("litellm.completion", fake):
        assert run().new_completions == 3
        assert run().new_completions == 0  # same limit: a retry would be cut off again
        pipeline.settings.default_max_tokens = 100
        fake.finish_reason = "stop"
        assert run().new_completions == 3
        assert run().new_completions == 0


class FakeGroq:
    """Stands in for litellm.completion; optionally exhausts one model after N calls."""

    def __init__(
        self,
        exhaust: str | None = None,
        after: int = 0,
        finish_reason: str = "stop",
        limit: str = "requests per day (RPD)",
    ) -> None:
        self.limit = limit
        self.finish_reason = finish_reason
        self.exhaust, self.after = exhaust, after
        self.calls: list[str] = []

    def __call__(self, **kwargs: object) -> SimpleNamespace:
        model = str(kwargs["model"])
        if model == self.exhaust and self.calls.count(model) >= self.after:
            raise _rate_limit(self.limit)
        self.calls.append(model)
        prompt = kwargs["messages"][-1]["content"]  # type: ignore[index]
        if "response_format" in kwargs:
            rows = [
                {"id": key, "correctness": 1, "faithfulness": 1, "reason": "ok"}
                for key in re.findall(r'<answer id="(\w)">', prompt)
            ]
            text = json.dumps({"answers": rows})
        else:
            text = f"Some undecidable reply from {model} [limits-02]."
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=text), finish_reason=self.finish_reason)],
            usage=SimpleNamespace(
                prompt_tokens=100, completion_tokens=20, total_tokens=120, cost=None
            ),
        )


@pytest.fixture
def pipeline(tmp_path: Path) -> RAGPipeline:
    settings = Settings(
        embedding_backend="tfidf",
        corpus_path=REPO / "data" / "sample_corpus" / "corpus.jsonl",
        vector_index_dir=tmp_path / "index",
        cost_log_path=tmp_path / "cost.jsonl",
        groq_api_key="gsk_test",
        tier_tokens_per_minute=10**9,
    )
    pipe = RAGPipeline(settings=settings, gateway=TieredGateway(settings=settings))
    pipe.ingest()
    return pipe


def test_runner_resumes_after_quota_exhaustion(pipeline: RAGPipeline, tmp_path: Path) -> None:
    items = [FAQ, MEDIUM]
    top = pipeline.settings.tier_top_model
    run_dir = tmp_path / "runs"

    first = FakeGroq(exhaust=top, after=1)  # one TOP answer, then no quota for judging
    with patch("litellm.completion", first):
        report = LabelingRunner(pipeline, run_dir, index_key="k").run(items)
    assert report.exhausted_models == {top}
    assert (report.new_completions, report.labeled) == (5, 0)

    second = FakeGroq()
    with patch("litellm.completion", second):
        report = LabelingRunner(pipeline, run_dir, index_key="k").run(items)
    assert report.complete
    assert (report.new_completions, report.judge_calls) == (1, 2)
    assert set(second.calls) == {top}  # cheap and mid answers came from the cache

    third = FakeGroq()
    with patch("litellm.completion", third):
        runner = LabelingRunner(pipeline, run_dir, index_key="k")
        assert runner.run(items).complete
        assert runner.run(items, limit=1).labeled == 1
    assert third.calls == []
    labels = read_jsonl(run_dir / "labels.jsonl", OracleLabel)
    assert {x.query_id for x in labels} == {FAQ.query_id, MEDIUM.query_id}
    assert all(x.oracle_tier is ModelTier.CHEAP and x.any_tier_passed for x in labels)


def test_minute_limit_on_one_model_does_not_stop_the_others(
    pipeline: RAGPipeline, tmp_path: Path
) -> None:
    pipeline.settings.max_retries_on_rate_limit = 0
    cheap = pipeline.settings.tier_cheap_model
    fake = FakeGroq(exhaust=cheap, limit="tokens per minute (TPM)")
    messages: list[str] = []
    with patch("litellm.completion", fake):
        report = LabelingRunner(
            pipeline, tmp_path / "r", index_key="k", progress=messages.append
        ).run([FAQ, MEDIUM])
    assert report.exhausted_models == {cheap}
    assert report.interrupted_by is None
    assert report.new_completions == 4
    assert "tokens per minute (TPM)" in messages[0]


def test_runner_saves_progress_on_provider_errors(pipeline: RAGPipeline, tmp_path: Path) -> None:
    error = litellm.exceptions.ServiceUnavailableError("down", llm_provider="groq", model="m")
    with patch("litellm.completion", side_effect=error):
        report = LabelingRunner(pipeline, tmp_path / "runs", index_key="k").run([FAQ])
    assert report.interrupted_by == "ServiceUnavailableError"
    assert not report.complete


EXTRA = "cerebras/gpt-oss-120b"


def test_top_work_is_shared_with_the_extra_host(pipeline: RAGPipeline, tmp_path: Path) -> None:
    top = pipeline.settings.tier_top_model
    pipeline.settings.cerebras_api_key = "csk-test"
    pipeline.settings.tier_tokens_per_minute = 1  # Room for one call per model per minute
    fake = FakeGroq()
    pacer_time = [0.0]

    def sleep(seconds: float) -> None:
        pacer_time[0] += seconds

    pacer = TokenPacer(
        1, overrides={EXTRA: (30_000, 5)}, clock=lambda: pacer_time[0], sleep=sleep
    )
    with patch("litellm.completion", fake):
        report = LabelingRunner(pipeline, tmp_path / "r", index_key="k", pacer=pacer).run(
            [FAQ, MEDIUM]
        )
    assert report.complete
    assert fake.calls.count(top) >= 1 and fake.calls.count(EXTRA) >= 1
    assert fake.calls.count(top) + fake.calls.count(EXTRA) == 4  # Two answers, two judge calls

    pipeline.settings.cerebras_api_key = None  # Saved answers still count without the key
    rerun = FakeGroq()
    with patch("litellm.completion", rerun):
        assert LabelingRunner(pipeline, tmp_path / "r", index_key="k").run([FAQ, MEDIUM]).complete
    assert rerun.calls == []


@pytest.mark.parametrize("failing", ["main quota", "extra credits"])
def test_one_host_carries_on_when_the_other_stops(
    pipeline: RAGPipeline, tmp_path: Path, failing: str
) -> None:
    top = pipeline.settings.tier_top_model
    pipeline.settings.cerebras_api_key = "csk-test"
    down, up = (top, EXTRA) if failing == "main quota" else (EXTRA, top)
    fake = FakeGroq(exhaust=top)

    def complete(**kwargs: object) -> SimpleNamespace:
        if kwargs["model"] == EXTRA and down == EXTRA:
            raise litellm.exceptions.APIError(402, "Payment required", "cerebras", EXTRA)
        if kwargs["model"] == top and down == EXTRA:
            fake.exhaust = None
        return fake(**kwargs)

    pacer = TokenPacer(10**9)
    pacer.delay = lambda m, n: 0.0 if m == down else 0.001  # type: ignore[method-assign]
    pacer.wait = lambda m, n: None  # type: ignore[method-assign]
    with patch("litellm.completion", complete):
        report = LabelingRunner(pipeline, tmp_path / "r", index_key="k", pacer=pacer).run([FAQ])
    assert report.complete
    assert report.exhausted_models == {down}
    assert report.interrupted_by is None
    assert fake.calls.count(up) == 2


def test_extra_host_must_serve_the_same_model(pipeline: RAGPipeline, tmp_path: Path) -> None:
    pipeline.settings.cerebras_api_key = "csk-test"
    pipeline.settings.label_top_extra_model = "cerebras/qwen-3.8-27b"
    with pytest.raises(ValueError, match="same model"):
        LabelingRunner(pipeline, tmp_path / "r", index_key="k")


def test_answers_named_in_the_question_go_to_the_judge() -> None:
    (item,) = parse_nexus_queries("R|a-1|Which is older, Alpha or Beta?|Alpha.|Alpha")
    assert rule_score(item, "Beta is older than Alpha. [a-1]") is None
    assert rule_score(item, "Alpha is older. [a-1]") is None


def test_sla_credit_reference_uses_the_discounted_fee() -> None:
    items = read_jsonl(REPO / "data" / "benchmark" / "queries.jsonl", BenchmarkItem)
    (item,) = [i for i in items if i.query_id == "single-doc-e4498347"]
    assert item.reference_answer.startswith("$475.")  # 25% of $2,000 less the 5% discount


JUDGE = "openrouter/vendor/independent-judge"


def _judge_with(pipeline: RAGPipeline, run_dir: Path, judge: str | None) -> FakeGroq:
    pipeline.settings.judge_model = judge
    pipeline.settings.openrouter_api_key = "sk-or-test"
    fake = FakeGroq()
    with patch("litellm.completion", fake):
        assert LabelingRunner(pipeline, run_dir, index_key="k").run([FAQ]).complete
    return fake


def test_a_separate_judge_grades_without_answering(pipeline: RAGPipeline, tmp_path: Path) -> None:
    first = _judge_with(pipeline, tmp_path / "r", JUDGE)
    assert first.calls.count(JUDGE) == 1
    assert first.calls.count(pipeline.settings.tier_top_model) == 1
    saved = read_jsonl(tmp_path / "r" / "judgments.jsonl", Judgment)
    assert {j.judge_model for j in saved} == {JUDGE}


def test_changing_the_judge_regrades_but_keeps_every_verdict(
    pipeline: RAGPipeline, tmp_path: Path
) -> None:
    top = pipeline.settings.tier_top_model
    _judge_with(pipeline, tmp_path / "r", JUDGE)
    assert _judge_with(pipeline, tmp_path / "r", None).calls == [top]
    assert _judge_with(pipeline, tmp_path / "r", JUDGE).calls == []


def test_judge_has_its_own_rate_limit(pipeline: RAGPipeline, tmp_path: Path) -> None:
    settings = pipeline.settings
    settings.judge_model, settings.judge_tokens_per_minute = JUDGE, 50
    settings.judge_requests_per_minute = 1
    pacer = LabelingRunner(pipeline, tmp_path / "r", index_key="k").pacer
    pacer.record(JUDGE, 1)
    pacer.record(settings.tier_top_model, 1)
    assert pacer.delay(JUDGE, 1) > 0
    assert pacer.delay(settings.tier_top_model, 1) == 0.0


@pytest.mark.parametrize(
    ("judge", "tested"),
    [
        (None, True),
        ("groq/openai/gpt-oss-120b", True),
        ("openrouter/openai/gpt-oss-20b:free", True),
        (JUDGE, False),
    ],
)
def test_judge_that_is_also_tested_is_detected(judge: str | None, tested: bool) -> None:
    assert Settings(judge_model=judge).judge_is_tested() is tested
