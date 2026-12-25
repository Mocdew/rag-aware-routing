"""RAG-aware retrieval quality feature extraction for difficulty & tier routing."""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from rag_router.schemas import RetrievalFeatures, ScoredChunk

# Softmax temperature scales cosine similarity margins (~0.02-0.25) into informative probabilities
DEFAULT_ENTROPY_TEMPERATURE = 0.10


def _normalized_softmax_entropy(scores: list[float], temperature: float) -> float:
    n = len(scores)
    if n <= 1:
        return 0.0
    arr = np.asarray(scores, dtype=np.float64) / max(1e-6, temperature)
    arr = arr - np.max(arr)  # numerical stability
    probs = np.exp(arr)
    probs = probs / np.sum(probs)
    entropy = -float(np.sum(probs * np.log(np.clip(probs, 1e-12, 1.0))))
    return float(min(1.0, max(0.0, entropy / math.log(n))))


def _normalized_doc_entropy(doc_ids: list[str]) -> float:
    """Normalized Shannon entropy of source document distribution in [0, 1].

    - 0.0: all retrieved chunks originate from a single source document.
    - 1.0: every retrieved chunk originates from a distinct source document.
    """
    n = len(doc_ids)
    if n <= 1:
        return 0.0
    counts = Counter(doc_ids)
    if len(counts) <= 1:
        return 0.0
    probs = np.asarray([c / n for c in counts.values()], dtype=np.float64)
    entropy = -float(np.sum(probs * np.log(probs)))
    # Normalize by log(n) so dispersion across all k slots reaches 1.0
    return float(min(1.0, max(0.0, entropy / math.log(n))))


def extract_retrieval_features(
    query: str,
    chunks: list[ScoredChunk],
    *,
    top_k: int = 5,
    entropy_temperature: float = DEFAULT_ENTROPY_TEMPERATURE,
) -> RetrievalFeatures:
    """Compute query + retrieval-quality features used by RAG-aware routers."""
    q_stripped = query.strip()
    q_words = q_stripped.split()

    if not chunks:
        return RetrievalFeatures(
            top_k=top_k,
            retrieved_count=0,
            top1_score=0.0,
            min_topk_score=0.0,
            mean_topk_score=0.0,
            std_topk_score=0.0,
            score_gap_1_2=0.0,
            score_gap_1_k=0.0,
            score_entropy=1.0,
            unique_doc_count=0,
            doc_dispersion=0.0,
            doc_entropy=0.0,
            query_char_len=len(q_stripped),
            query_word_count=len(q_words),
            context_token_estimate=0,
        )

    scores = [float(c.score) for c in chunks]
    doc_ids = [c.chunk.doc_id for c in chunks]
    unique_docs = len(set(doc_ids))
    n = len(chunks)

    top1 = scores[0]
    min_k = scores[-1]
    mean_k = float(np.mean(scores))
    std_k = float(np.std(scores)) if n > 1 else 0.0
    gap_1_2 = float(scores[0] - scores[1]) if n >= 2 else 0.0
    gap_1_k = float(scores[0] - scores[-1]) if n >= 2 else 0.0

    total_context_chars = sum(len(c.chunk.text) for c in chunks)
    context_token_est = max(1, round(total_context_chars / 4.0))

    return RetrievalFeatures(
        top_k=top_k,
        retrieved_count=n,
        top1_score=round(top1, 6),
        min_topk_score=round(min_k, 6),
        mean_topk_score=round(mean_k, 6),
        std_topk_score=round(std_k, 6),
        score_gap_1_2=round(gap_1_2, 6),
        score_gap_1_k=round(gap_1_k, 6),
        score_entropy=round(_normalized_softmax_entropy(scores, entropy_temperature), 6),
        unique_doc_count=unique_docs,
        doc_dispersion=round(unique_docs / n, 6),
        doc_entropy=round(_normalized_doc_entropy(doc_ids), 6),
        query_char_len=len(q_stripped),
        query_word_count=len(q_words),
        context_token_estimate=context_token_est,
    )
