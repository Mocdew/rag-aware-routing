"""Unit tests for RAG-aware retrieval quality feature extraction."""

from __future__ import annotations

import pytest

from rag_router.rag.features import extract_retrieval_features
from rag_router.schemas import DocumentChunk, ScoredChunk


def _make_scored_chunk(doc_id: str, idx: int, score: float) -> ScoredChunk:
    chunk = DocumentChunk(
        chunk_id=f"{doc_id}#c{idx}",
        doc_id=doc_id,
        title=f"Title {doc_id}",
        chunk_index=idx,
        text="Sample technical documentation text covering rate limits and quotas.",
    )
    return ScoredChunk(chunk=chunk, score=score, rank=idx + 1)


def test_single_doc_sharp_match_vs_multi_doc_flat_match() -> None:
    # Case 1: Clean single-document match with sharp top-1 margin
    single_doc_chunks = [
        _make_scored_chunk("limits-02", 0, 0.84),
        _make_scored_chunk("limits-02", 1, 0.61),
        _make_scored_chunk("limits-02", 2, 0.58),
        _make_scored_chunk("limits-02", 3, 0.52),
    ]
    f_single = extract_retrieval_features(
        "What is the Pro plan rate limit?", single_doc_chunks, top_k=4
    )

    # Case 2: Multi-document query pulling tightly clustered scores from 4 distinct docs
    multi_doc_chunks = [
        _make_scored_chunk("webhooks-04", 0, 0.63),
        _make_scored_chunk("sla-05", 0, 0.62),
        _make_scored_chunk("failover-08", 0, 0.61),
        _make_scored_chunk("residency-07", 0, 0.60),
    ]
    f_multi = extract_retrieval_features(
        "How do webhook retries interact with SLA credits during a strict-residency regional outage?",
        multi_doc_chunks,
        top_k=4,
    )

    assert f_single.unique_doc_count == 1
    assert f_single.doc_dispersion == pytest.approx(0.25)
    assert f_single.doc_entropy == pytest.approx(0.0)
    assert f_single.score_gap_1_2 == pytest.approx(0.23)

    assert f_multi.unique_doc_count == 4
    assert f_multi.doc_dispersion == pytest.approx(1.0)
    assert f_multi.doc_entropy == pytest.approx(1.0)
    assert f_multi.score_gap_1_2 == pytest.approx(0.01)

    # Score entropy must be substantially higher for the flat 4-way tie than the peaked match
    assert f_multi.score_entropy > f_single.score_entropy
    assert len(f_multi.to_feature_dict()) == 13


def test_empty_retrieval_features_safe_defaults() -> None:
    f_empty = extract_retrieval_features("Hello there", [], top_k=5)
    assert f_empty.retrieved_count == 0
    assert f_empty.top1_score == 0.0
    assert f_empty.unique_doc_count == 0
    assert f_empty.query_word_count == 2
