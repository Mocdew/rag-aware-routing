"""The system prompt covers small talk without loosening grounding."""

from __future__ import annotations

from rag_router.rag.prompts import RAG_SYSTEM_PROMPT


def test_small_talk_is_exempt_but_facts_stay_grounded() -> None:
    small_talk, facts = RAG_SYSTEM_PROMPT.split("For everything else")
    assert "small talk" in small_talk and "cite nothing" in small_talk
    assert "Do not state facts" in small_talk
    assert "question that comes with a greeting" in facts
    assert "ONLY the retrieved context" in facts and "[doc_id]" in facts
    assert "rather than guessing" in facts
