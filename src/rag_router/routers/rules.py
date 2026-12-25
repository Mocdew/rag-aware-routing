"""Router v1: hand-written rules over the query text only."""

from __future__ import annotations

import re

from rag_router.routers.base import RoutingDecision
from rag_router.schemas import ModelTier, RetrievalFeatures

_CHITCHAT = re.compile(
    r"^\s*(?:hi|hello|hey|yo|good (?:morning|afternoon|evening)|thanks|thank you|bye|goodbye|"
    r"see you|ok|okay|cheers|sorry|nice to meet you|never ?mind)\b",
    re.IGNORECASE,
)
_COMPARISON = re.compile(
    r"\b(?:compare|compared|versus|vs|differ|difference|differences|between|both|same|"
    r"cheaper|higher|lower|older|younger|larger|smaller|first|than)\b",
    re.IGNORECASE,
)
_CONDITIONAL = re.compile(
    r"\b(?:if|when|while|unless|although|though|but|after|before|during|without|because|despite)\b",
    re.IGNORECASE,
)
_CONJUNCTION = re.compile(r"\b(?:and|or|as well as)\b", re.IGNORECASE)
_QUESTION_WORD = re.compile(
    r"\b(?:what|which|who|whose|where|when|why|how|can|could|does|do|is|are|will|would|should)\b",
    re.IGNORECASE,
)
MAX_CHITCHAT_WORDS = 10


def lexical_features(query: str) -> dict[str, float]:
    """Query-only complexity signals, shared by all three routers."""
    words = query.split()
    return {
        "lex_word_count": float(len(words)),
        "lex_avg_word_len": sum(map(len, words)) / len(words) if words else 0.0,
        "lex_sentence_count": float(len(re.findall(r"[.!?]+(?:\s|$)", query)) or 1),
        "lex_comma_count": float(query.count(",")),
        "lex_digit_tokens": float(len(re.findall(r"\d[\d,.]*", query))),
        "lex_comparisons": float(len(_COMPARISON.findall(query))),
        "lex_conditionals": float(len(_CONDITIONAL.findall(query))),
        "lex_conjunctions": float(len(_CONJUNCTION.findall(query))),
        "lex_question_words": float(len(_QUESTION_WORD.findall(query))),
        "lex_is_chitchat": float(is_chitchat(query)),
    }


def is_chitchat(query: str) -> bool:
    words = len(query.split())
    return words <= 2 or (words <= MAX_CHITCHAT_WORDS and _CHITCHAT.match(query) is not None)


class RuleBasedRouter:
    """Adds up query complexity points; ignores retrieval features by design."""

    MID_SCORE = 2
    TOP_SCORE = 5

    @property
    def name(self) -> str:
        return "router-v1-rules"

    def route(
        self, query: str, retrieval_features: RetrievalFeatures | None = None
    ) -> RoutingDecision:
        if is_chitchat(query):
            return RoutingDecision(tier=ModelTier.CHEAP, reason="Conversational or tiny query.")

        f = lexical_features(query)
        points = {
            "length": int(f["lex_word_count"] >= 13) + int(f["lex_word_count"] >= 24),
            "comparison": int(f["lex_comparisons"] > 0),
            "condition": int(f["lex_conditionals"] > 0),
            "conjunction": int(f["lex_conjunctions"] > 0),
            "multi-part": int(f["lex_question_words"] >= 3 or query.count("?") >= 2),
        }
        score = sum(points.values())
        if score >= self.TOP_SCORE:
            tier = ModelTier.TOP
        elif score >= self.MID_SCORE:
            tier = ModelTier.MID
        else:
            tier = ModelTier.CHEAP
        signals = ", ".join(name for name, value in points.items() if value) or "none"
        return RoutingDecision(tier=tier, reason=f"Complexity score {score} (signals: {signals}).")
