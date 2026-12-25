"""Paragraph-aware overlapping text chunker for RAG ingestion."""

from __future__ import annotations

from rag_router.schemas import Document, DocumentChunk


def chunk_document(
    doc: Document,
    *,
    chunk_size_chars: int = 700,
    chunk_overlap_chars: int = 120,
) -> list[DocumentChunk]:
    """Split a Document into overlapping chunks while respecting paragraph boundaries."""
    if chunk_size_chars <= 0:
        raise ValueError("chunk_size_chars must be positive")
    overlap = max(0, min(chunk_overlap_chars, chunk_size_chars // 2))

    paragraphs = [p.strip() for p in doc.text.split("\n\n") if p.strip()]
    if not paragraphs:
        return []

    raw_chunks: list[str] = []
    current = ""

    for para in paragraphs:
        # If a single paragraph exceeds chunk_size_chars, slice it cleanly by character window
        if len(para) > chunk_size_chars:
            if current:
                raw_chunks.append(current)
                current = ""
            step = max(1, chunk_size_chars - overlap)
            for start in range(0, len(para), step):
                piece = para[start : start + chunk_size_chars].strip()
                if piece:
                    raw_chunks.append(piece)
                if start + chunk_size_chars >= len(para):
                    break
            continue

        candidate = f"{current}\n\n{para}" if current else para
        if len(candidate) <= chunk_size_chars:
            current = candidate
        else:
            raw_chunks.append(current)
            tail = current[-overlap:].strip() if overlap > 0 else ""
            current = f"{tail}\n\n{para}".strip() if tail else para
            if len(current) > chunk_size_chars:
                current = para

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
