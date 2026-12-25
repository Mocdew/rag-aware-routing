"""Routers v1-v3 on synthetic labels, evaluation metrics, and the full CLI flow offline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from rag_router.cli import main
from rag_router.dataset.schemas import BenchmarkItem, QueryKind
from rag_router.eval.policies import (
    LabeledQuery,
    choose_tiers,
    compare_policies,
    evaluate_policy,
)
from rag_router.labeling.schemas import OracleLabel, TierOutcome
from rag_router.routers import QueryMLRouter, RAGAwareRouter, RuleBasedRouter
from rag_router.routers.rag_aware import ALL_FEATURES, RETRIEVAL_FEATURES
from rag_router.routers.training import TrainingExample, decide, predict_tier_proba
from rag_router.schemas import ModelTier, RetrievalFeatures

REPO = Path(__file__).resolve().parents[1]


def _features(top1: float = 0.8, docs: int = 2) -> RetrievalFeatures:
    return RetrievalFeatures(
        top_k=5,
        retrieved_count=5,
        top1_score=top1,
        min_topk_score=top1 - 0.1,
        mean_topk_score=top1 - 0.05,
        std_topk_score=0.03,
        score_gap_1_2=0.02,
        score_gap_1_k=0.1,
        score_entropy=0.9,
        unique_doc_count=docs,
        doc_dispersion=docs / 5,
        doc_entropy=0.5,
        query_char_len=30,
        query_word_count=6,
        context_token_estimate=600,
    )


def _examples(n: int = 90) -> list[TrainingExample]:
    """Query text is uninformative; only top1_score reveals the oracle tier."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n):
        rank = i % 3
        rows.append(
            TrainingExample(
                query=f"Question {rng.integers(1000)} about topic {rng.integers(50)}?",
                features=_features(top1=0.9 - 0.2 * rank + rng.normal(0, 0.02)),
                oracle_tier=list(ModelTier)[rank],
                group_id=f"g{i}",
                passed=(rank == 0, rank <= 1, True),
                cost_usd=(0.0001, 0.0004, 0.002),
            )
        )
    return rows


def test_rule_router_uses_only_the_query() -> None:
    router = RuleBasedRouter()
    assert router.route("Hi there!").tier is ModelTier.CHEAP
    assert router.route("What is the support email address?").tier is ModelTier.CHEAP
    hard = (
        "If our endpoint is down during a regional outage, how do webhook retries compare with "
        "sandbox retries, and what happens to the events after the last attempt fails?"
    )
    assert router.route(hard).tier is ModelTier.TOP
    assert router.route(hard, _features(0.9)) == router.route(hard, _features(0.1))


def test_decision_rule_and_missing_classes() -> None:
    proba = np.array([[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.1, 0.2, 0.7]])
    assert decide(proba, 0.6).tolist() == [0, 1, 2]

    class TwoClassModel:
        classes_ = np.array([0, 2])

        def predict_proba(self, x: list[str]) -> np.ndarray:
            return np.array([[0.4, 0.6]])

    assert predict_tier_proba(TwoClassModel(), ["q"]).tolist() == [[0.4, 0.0, 0.6]]


def test_v3_learns_from_retrieval_what_v2_cannot(tmp_path: Path) -> None:
    examples = _examples()
    v2, oof, v2_cv = QueryMLRouter.train(examples)
    v3, v3_cv = RAGAwareRouter.train(examples, query_router=v2, v2_oof_proba=oof)

    assert v3_cv.log_loss < v2_cv.log_loss
    assert v3_cv.accuracy > 0.8
    assert len(RETRIEVAL_FEATURES) == 13
    importance = v3.metadata["permutation_importance"]
    assert set(importance) == set(ALL_FEATURES)
    assert next(iter(importance)) in {"top1_score", "min_topk_score", "mean_topk_score"}
    ablation = v3.metadata["ablation"]
    assert ablation["query + scores"]["log_loss"] < ablation["query only"]["log_loss"]

    v3.save(tmp_path)
    loaded = RAGAwareRouter.load(tmp_path)
    strong, weak = _features(0.9), _features(0.5)
    assert loaded.route("Question 1?", strong) == v3.route("Question 1?", strong)
    assert loaded.route("Question 1?", strong).tier is ModelTier.CHEAP
    assert loaded.route("Question 1?", weak).tier is ModelTier.TOP
    assert "used v2" in loaded.route("Question 1?").reason


def test_training_handles_a_single_tier_and_rejects_tiny_sets() -> None:
    examples = [ex for ex in _examples() if ex.oracle_tier is ModelTier.CHEAP]
    router, _, _ = QueryMLRouter.train(examples)
    assert router.route("Anything?").tier is ModelTier.CHEAP
    with pytest.raises(ValueError, match="at least"):
        QueryMLRouter.train(examples[:3])


def _row(idx: int, passed: tuple[bool, bool, bool], oracle: ModelTier) -> LabeledQuery:
    outcomes = {
        tier: TierOutcome(
            quality=float(ok),
            passed=ok,
            method="rule",
            cost_usd=cost,
            latency_ms=1.0,
            has_valid_citation=True,
            truncated=False,
            token_f1=0.0,
        )
        for tier, ok, cost in zip(ModelTier, passed, (1.0, 2.0, 10.0), strict=True)
    }
    item = BenchmarkItem(
        query_id=f"q{idx}",
        query="What is it?",
        kind=QueryKind.FAQ,
        difficulty_bucket=QueryKind.FAQ.bucket,
        source="nexus",
        reference_answer="x",
        group_id=f"g{idx}",
    )
    label = OracleLabel(
        query_id=item.query_id,
        oracle_tier=oracle,
        any_tier_passed=any(passed),
        outcomes=outcomes,
        features=_features(),
    )
    return LabeledQuery(item, label)


def test_policy_metrics() -> None:
    rows = [
        _row(0, (True, True, True), ModelTier.CHEAP),
        _row(1, (False, True, True), ModelTier.MID),
        _row(2, (False, False, True), ModelTier.TOP),
        _row(3, (False, False, False), ModelTier.CHEAP),
    ]
    chosen = choose_tiers(rows, [])
    cheap = evaluate_policy("always-cheap", rows, chosen["always-cheap"])
    top = evaluate_policy("always-top", rows, chosen["always-top"])
    oracle = evaluate_policy("oracle", rows, chosen["oracle"])

    assert (cheap.pass_rate, top.pass_rate, oracle.pass_rate) == (0.25, 0.75, 0.75)
    assert (cheap.savings_vs_top_pct, top.savings_vs_top_pct) == (90.0, 0.0)
    assert oracle.savings_vs_top_pct == pytest.approx(65.0)
    assert (oracle.oracle_accuracy, oracle.oracle_macro_f1) == (1.0, 1.0)
    assert oracle.tier_share[ModelTier.CHEAP] == 0.5

    same = compare_policies(rows, chosen, candidate="oracle", baseline="oracle")
    assert not same.conclusive
    cheaper = compare_policies(rows, chosen, candidate="always-cheap", baseline="always-top")
    assert cheaper.conclusive and cheaper.cost_diff_pct == -90.0


def test_cli_label_train_evaluate_and_query_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    root = tmp_path / "benchmark"
    root.mkdir()
    for name in ("queries.jsonl", "corpus.jsonl"):
        (root / name).symlink_to(REPO / "data" / "benchmark" / name)
    monkeypatch.setenv("CORPUS_PATH", str(REPO / "data" / "sample_corpus" / "corpus.jsonl"))
    monkeypatch.chdir(tmp_path)
    models = str(tmp_path / "models")
    bench = ["--benchmark-dir", str(root)]

    assert main(["train", *bench, "--models-dir", models, "--dry-run"]) == 1  # nothing labeled
    assert main(["label", *bench, "--dry-run", "--backend", "tfidf", "--limit", "120"]) == 0
    assert main(["train", *bench, "--models-dir", models, "--dry-run"]) == 0
    assert main(["evaluate", *bench, "--models-dir", models, "--dry-run"]) == 0

    report = (root / "results" / "report-dry-run.md").read_text()
    for policy in (
        "always-cheap",
        "always-mid",
        "always-top",
        "router-v1-rules",
        "router-v2-query-ml",
        "router-v3-rag-aware",
        "oracle",
    ):
        assert f"| {policy} |" in report
    assert "simulated" in report
    assert not (root / "runs" / "live").exists()

    query = ["query", "What is the Pro plan rate limit?", "--dry-run", "--backend", "tfidf"]
    for router in ("v1", "v2", "v3"):
        args = [*query, "--router", router, "--models-dir", f"{models}/dry-run"]
        assert main(args) == 0
    assert main([*query, "--router", "v3", "--models-dir", str(tmp_path / "none")]) == 1
    assert "rag-router train" in capsys.readouterr().out
