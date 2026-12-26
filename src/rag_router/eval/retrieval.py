"""Offline check of whether retrieval returns the text that each question needs."""

from __future__ import annotations

import re
from collections import defaultdict
from dataclasses import dataclass

from rag_router.dataset.schemas import BenchmarkItem
from rag_router.rag.chunker import split_sentences
from rag_router.schemas import Document, RetrievalResult

_PARAGRAPH_GROUP = re.compile(r":p(\d+)$")


@dataclass(frozen=True)
class RetrievalHit:
    """What one question got. `paragraph` is None when its source paragraph is not recorded."""

    every_document: bool
    full_text: bool
    paragraph: bool | None


def _squash(text: str) -> str:
    return " ".join(text.split())


def _paragraphs(doc: Document) -> list[str]:
    return [p.strip() for p in doc.text.split("\n\n") if p.strip()]


def _contains(chunks: list[str], paragraph: str) -> bool:
    """Every sentence of the paragraph is uncut in some chunk."""
    return all(any(_squash(s) in c for c in chunks) for s in split_sentences(paragraph))


def check_retrieval(
    item: BenchmarkItem, retrieval: RetrievalResult, docs: dict[str, Document]
) -> RetrievalHit | None:
    """Compare retrieved chunks with the source documents; None if the question has none."""
    if not item.gold_doc_ids:
        return None
    found: dict[str, list[str]] = defaultdict(list)
    for scored in retrieval.chunks:
        found[scored.chunk.doc_id].append(_squash(scored.chunk.text))
    paragraph = None
    if match := _PARAGRAPH_GROUP.search(item.group_id):
        gold = item.gold_doc_ids[0]
        paragraph = _contains(found[gold], _paragraphs(docs[gold])[int(match[1]) - 1])
    return RetrievalHit(
        every_document=all(found[d] for d in item.gold_doc_ids),
        full_text=all(_contains(found[d], p) for d in item.gold_doc_ids for p in _paragraphs(docs[d])),
        paragraph=paragraph,
    )
