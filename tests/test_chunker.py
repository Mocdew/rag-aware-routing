"""Chunks never start or end inside a word, nor inside a sentence that fits in one chunk."""

from __future__ import annotations

from pathlib import Path

import pytest

from rag_router.dataset.schemas import BenchmarkItem, QueryKind
from rag_router.eval.retrieval import RetrievalHit, check_retrieval
from rag_router.rag.chunker import chunk_document, split_sentences
from rag_router.rag.features import extract_retrieval_features
from rag_router.rag.pipeline import load_corpus_jsonl
from rag_router.schemas import Document, RetrievalResult, ScoredChunk

REPO = Path(__file__).resolve().parents[1]
CORPUS = load_corpus_jsonl(REPO / "data" / "benchmark" / "corpus.jsonl")


def _doc(text: str) -> Document:
    return Document(doc_id="d", title="T", text=text)


def test_split_sentences_keeps_abbreviations_and_decimals_together() -> None:
    text = "Dr. A. Smith paid $1.50 in the U.S. Army shop. Was it fair? Yes (mostly.) It was."
    assert split_sentences(text) == [
        "Dr. A. Smith paid $1.50 in the U.S. Army shop.",
        "Was it fair?",
        "Yes (mostly.)",
        "It was.",
    ]


def test_benchmark_chunks_cut_no_word_and_no_sentence_that_fits() -> None:
    for doc in CORPUS:
        sentences = {s for p in doc.text.split("\n\n") for s in split_sentences(p.strip())}
        too_long = [s for s in sentences if len(s) > 700]
        words = set(doc.text.split())
        chunks = chunk_document(doc)
        for chunk in chunks:
            assert len(chunk.text) <= 700
            assert set(chunk.text.split()) <= words
            for part in chunk.text.split("\n\n"):
                for sentence in split_sentences(part):
                    assert sentence in sentences or any(sentence in s for s in too_long)
        assert all(any(s in c.text for c in chunks) for s in sentences if len(s) <= 700)


def test_overlap_repeats_whole_sentences_only_when_they_fit() -> None:
    text = f"{'A' * 80} one. Short end.\n\n{'B' * 80} two."
    first, second = chunk_document(_doc(text), chunk_size_chars=120, chunk_overlap_chars=20)
    assert first.text.endswith("Short end.")
    assert second.text.startswith("Short end.\n\nB")
    _, second = chunk_document(_doc(text), chunk_size_chars=120, chunk_overlap_chars=5)
    assert second.text.startswith("B")


def test_a_sentence_longer_than_a_chunk_breaks_between_words() -> None:
    text = " ".join(f"word{i}" for i in range(60))
    chunks = chunk_document(_doc(text), chunk_size_chars=50)
    assert " ".join(c.text for c in chunks).split() == text.split()
    assert [len(c.text) for c in chunk_document(_doc("x" * 120), chunk_size_chars=50)] == [50, 50, 20]


def test_edge_cases() -> None:
    assert chunk_document(_doc(" \n\n ")) == []
    with pytest.raises(ValueError, match="positive"):
        chunk_document(_doc("a"), chunk_size_chars=0)


def test_check_retrieval_needs_uncut_text() -> None:
    doc = _doc("First fact here. Second fact there.\n\nOther paragraph.")
    item = BenchmarkItem(
        query_id="q",
        query="?",
        kind=QueryKind.FAQ,
        difficulty_bucket=QueryKind.FAQ.bucket,
        source="nexus",
        reference_answer="x",
        gold_doc_ids=["d"],
        group_id="d:p1",
    )

    def hit(text: str) -> RetrievalHit | None:
        chunk = chunk_document(doc)[0].model_copy(update={"text": text})
        scored = [ScoredChunk(chunk=chunk, score=1.0, rank=1)]
        features = extract_retrieval_features("?", scored, top_k=1)
        retrieval = RetrievalResult(query="?", chunks=scored, features=features, latency_ms=0.0)
        return check_retrieval(item, retrieval, {"d": doc})

    cut = hit("st fact here. Second fact there.")
    assert (cut.every_document, cut.paragraph, cut.full_text) == (True, False, False)
    whole = hit("First fact here. Second fact there.")
    assert (whole.paragraph, whole.full_text) == (True, False)
    assert hit(doc.text).full_text
    assert check_retrieval(item.model_copy(update={"gold_doc_ids": []}), None, {}) is None
