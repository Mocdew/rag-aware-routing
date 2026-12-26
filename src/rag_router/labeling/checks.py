"""Deterministic answer checks that settle clear cases without spending judge quota."""

from __future__ import annotations

import re
from collections import Counter

from rag_router.answer_text import cited_doc_ids, is_abstention, normalize, strip_citations
from rag_router.dataset.schemas import BenchmarkItem, QueryKind

_HEDGE = re.compile(
    r"\b(?:however|general knowledge|generally|typically|commonly|usually|that said|"
    r"outside (?:of )?the (?:provided |retrieved )?context|as far as i know)\b"
)
_CONTRAST = re.compile(r"\b(?:but|however|although|though|whereas|while|only|except)\b")
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
MAX_ABSTENTION_WORDS = 120
MAX_CHITCHAT_WORDS = 80


def contains_fact(answer: str, fact: str) -> bool:
    """Whole-token containment, so '60' does not match '600' and '1' does not match '1.5'."""
    pattern = rf"(?<![\w.]){re.escape(normalize(fact))}(?![\w]|\.\d)"
    return re.search(pattern, normalize(strip_citations(answer))) is not None


def has_required_facts(answer: str, facts: list[list[str]]) -> bool:
    return bool(facts) and all(any(contains_fact(answer, alt) for alt in alts) for alts in facts)


def _f1_tokens(text: str) -> list[str]:
    return re.findall(r"\w+", _ARTICLES.sub(" ", normalize(strip_citations(text))))


def token_f1(answer: str, reference: str) -> float:
    pred, gold = _f1_tokens(answer), _f1_tokens(reference)
    overlap = sum((Counter(pred) & Counter(gold)).values())
    if not overlap:
        return 0.0
    precision, recall = overlap / len(pred), overlap / len(gold)
    return 2 * precision * recall / (precision + recall)


def rule_score(item: BenchmarkItem, answer: str) -> tuple[float, str] | None:
    """Return (score, reason) when rules alone are conclusive, or None to ask the LLM judge."""
    text = normalize(answer)
    words = len(text.split())
    if not text:
        return 0.0, "Empty answer."

    abstained = is_abstention(answer)
    if item.kind is QueryKind.CHITCHAT:
        if words <= MAX_CHITCHAT_WORDS and not abstained and not cited_doc_ids(answer):
            return 1.0, "Short conversational reply."
        return None

    if item.is_unanswerable:
        if abstained and words <= MAX_ABSTENTION_WORDS and not _HEDGE.search(text):
            return 1.0, "Clean abstention on an unanswerable query."
        return None

    if item.kind in (QueryKind.FAQ, QueryKind.HOTPOT, QueryKind.REASONING):
        found = has_required_facts(answer, item.required_facts)
        # An abstention that cites sources may be a partial answer, which the judge must weigh
        if not found and abstained and not cited_doc_ids(answer):
            return 0.0, "Abstained without giving the expected fact."
        # Yes/no answers can appear incidentally, so they only count as the opening word
        if normalize(item.reference_answer) in ("yes", "no"):
            opening = re.match(r"\W*(yes|no)\b", text)
            # "Yes, A was, but B was not" means no to "Were both...?", so only an unqualified
            # match is conclusive and the judge reads everything else
            if (
                opening is None
                or opening.group(1) != normalize(item.reference_answer)
                or _CONTRAST.search(text)
            ):
                return None
            return 1.0, "Yes/no answer matches the reference."
        # When the question already names the answer ("A or B?"), a wrong choice also contains it
        named_in_query = has_required_facts(item.query, item.required_facts)
        if found and not abstained and not named_in_query:
            return 1.0, "Contains every required fact."
    return None
