"""System prompt and context formatting shared by every tier."""

from __future__ import annotations

from rag_router.schemas import ScoredChunk

RAG_SYSTEM_PROMPT = (
    "You are an accurate technical assistant. Answer the user's question using ONLY "
    "the retrieved context passages below. Cite source IDs in brackets like [doc_id] "
    "when referencing facts. If the context does not contain enough information to answer, "
    "state clearly what is missing rather than guessing."
)


def format_rag_prompt(query: str, chunks: list[ScoredChunk]) -> str:
    if not chunks:
        return f"Context:\n(No relevant documents retrieved.)\n\nQuestion:\n{query}"

    blocks: list[str] = []
    for item in chunks:
        c = item.chunk
        blocks.append(
            f"[{c.doc_id} | {c.title} | score={item.score:.3f}]\n{c.text}"
        )
    joined_context = "\n\n---\n\n".join(blocks)
    return f"Retrieved Context:\n\n{joined_context}\n\nQuestion:\n{query}"
