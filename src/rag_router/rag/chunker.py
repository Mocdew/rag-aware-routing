"""Paragraph- and sentence-aware overlapping text chunker for RAG ingestion."""

from __future__ import annotations

import re

from rag_router.schemas import Document, DocumentChunk

# Part of the benchmark index key; change it whenever the same settings give different chunks
CHUNKER_VERSION = "sentences-2"

_SENTENCE_GAP = re.compile(r"[.!?][\"')\]]*\s+(?=[\"'(\[`$]*[A-Z0-9])")
# Full stops that rarely end a sentence: initials ("J. Smith", "U.S. Army") and short titles
_ABBREVIATION = re.compile(
    r"\b(?:[A-Z]|Dr|Mr|Mrs|Ms|St|Jr|Sr|vs|No|Inc|Ltd|Co|Corp|Mt|Ft|Lt|Col|Gen|Sgt|Capt|Rev|Prof"
    r"|e\.g|i\.e)\.$"
)


def split_sentences(paragraph: str) -> list[str]:
    """Split on sentence ends. A missed boundary only makes a longer piece; none cuts a word."""
    sentences: list[str] = []
    start = 0
    for match in _SENTENCE_GAP.finditer(paragraph):
        if _ABBREVIATION.search(paragraph[start : match.start() + 1]):
            continue
        sentences.append(paragraph[start : match.end()].strip())
        start = match.end()
    if rest := paragraph[start:].strip():
        sentences.append(rest)
    return sentences


def _split_words(sentence: str, limit: int) -> list[str]:
    """Break a sentence that is too long for one chunk between words, or inside one huge word."""
    pieces: list[str] = []
    while len(sentence) > limit:
        cut = sentence.rfind(" ", 0, limit + 1)
        cut = cut if cut > 0 else limit
        pieces.append(sentence[:cut].strip())
        sentence = sentence[cut:].strip()
    return [*pieces, sentence]


def _overlap_tail(chunk: str, limit: int) -> str:
    """Whole sentences from the end of the chunk's last paragraph that fit in `limit`."""
    tail = ""
    for sentence in reversed(split_sentences(chunk.rsplit("\n\n", 1)[-1])):
        candidate = f"{sentence} {tail}".strip()
        if len(candidate) > limit:
            break
        tail = candidate
    return tail


def chunk_document(
    doc: Document,
    *,
    chunk_size_chars: int = 700,
    chunk_overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Pack whole paragraphs into chunks, and whole sentences where a paragraph is too long.

    Consecutive chunks share trailing sentences only when those fit in the overlap.
    """
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")
    overlap = max(0, min(chunk_overlap_chars, chunk_size_chars // 2))

    pieces: list[tuple[str, str]] = []  # (separator from the previous piece, text)
    for para in filter(None, (p.strip() for p in doc.text.split("\n\n"))):
        parts = [para]
        if len(para) > chunk_size_chars:
            parts = [w for s in split_sentences(para) for w in _split_words(s, chunk_size_chars)]
        pieces += [("\n\n" if i == 0 else " ", part) for i, part in enumerate(parts)]

    raw_chunks: list[str] = []
    current = ""
    for separator, text in pieces:
        candidate = f"{current}{separator}{text}" if current else text
        if len(candidate) <= chunk_size_chars:
            current = candidate
            continue
        raw_chunks.append(current)
        tail = _overlap_tail(current, overlap)
        current = f"{tail}{separator}{text}" if tail else text
        if len(current) > chunk_size_chars:
            current = text
    if current:
        raw_chunks.append(current)

    return [
        DocumentChunk(
            chunk_id=f"{doc.doc_id}#c{idx}",
            doc_id=doc.doc_id,
            title=doc.title,
            category=doc.category,
            chunk_index=idx,
            text=chunk_text,
            metadata=dict(doc.metadata),
        )
        for idx, chunk_text in enumerate(raw_chunks)
    ]


def chunk_documents(
    docs: list[Document],
    *,
    chunk_size_chars: int = 700,
    chunk_overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Chunk a collection of Documents in deterministic order."""
    chunks: list[DocumentChunk] = []
    for doc in docs:
        chunks.extend(
            chunk_document(
                doc,
                chunk_size_chars=chunk_size_chars,
                chunk_overlap_chars=chunk_overlap_chars,
            )
        )
    return chunks
