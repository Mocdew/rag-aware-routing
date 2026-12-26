"""System prompt and context formatting shared by every tier."""

from __future__ import annotations

from rag_router.schemas import ScoredChunk

# Answers in the published v1 run were produced with this text and are looked up by its hash
RAG_SYSTEM_PROMPT_V1 = (
    "You are an accurate technical assistant. Answer the user's question using ONLY "
    "the retrieved context passages below. Cite source IDs in brackets like [doc_id] "
    "when referencing facts. If the context does not contain enough information to answer, "
    "state clearly what is missing rather than guessing."
)

RAG_SYSTEM_PROMPT = (
    "You are an accurate technical assistant that answers questions about a set of documents.\n\n"
    "If the message is only a greeting, thanks, a goodbye or other small talk, reply in one or "
    "two short, friendly sentences. Ignore the retrieved context, cite nothing and do not mention "
    "missing information. If asked, say that you are an AI assistant. Do not state facts about "
    "the documents or their subject in such a reply.\n\n"
    "For everything else, including a question that comes with a greeting, answer using ONLY the "
    "retrieved context passages below. Cite source IDs in brackets like [doc_id] when "
    "referencing facts. If the context does not contain enough information to answer, state "
    "clearly what is missing rather than guessing."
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
