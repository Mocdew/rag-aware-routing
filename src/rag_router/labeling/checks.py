"""Deterministic answer checks that settle clear cases without spending judge quota."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter

from rag_router.dataset.schemas import BenchmarkItem, QueryKind

_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2212"), "-")
_QUOTES = {0x2018: "'", 0x2019: "'", 0x201C: '"', 0x201D: '"'}
_CITATION = re.compile(r"\[([^\[\]]+)\]|【([^【】]+)】")
_ABSTENTION = re.compile(
    r"\b(?:do(?:es)? not|don't|doesn't|did not|didn't|is not|isn't|are not|aren't|was not|not)\s+"
    r"(?:\w+\s+){0,3}?(?:contain|include|mention|provide|specif|state|cover|list|document|"
    r"describe|have|address|give|discuss|identif|available|enough|sufficient)"
    r"|\bno (?:\w+\s+){0,3}?(?:information|mention|details?|data|reference|documentation)\b"
    r"|\b(?:cannot|can't|can not|unable to) (?:\w+\s+)?(?:answer|determine|find|provide|say|tell)\b"
    r"|\binsufficient (?:information|context)\b"
)
_HEDGE = re.compile(
    r"\b(?:however|general knowledge|generally|typically|commonly|usually|that said|"
    r"outside (?:of )?the (?:provided |retrieved )?context|as far as i know)\b"
)
_ARTICLES = re.compile(r"\b(?:a|an|the)\b")
MAX_ABSTENTION_WORDS = 120
MAX_CHITCHAT_WORDS = 80


def normalize(text: str) -> str:
    """Lowercase and fold the typographic variants that models use around numbers and names."""
    folded = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES).lower()
    folded = re.sub(r"[*`]", "", folded)
    folded = re.sub(r"(?<=\d),(?=\d{3}\b)", "", folded)
    return re.sub(r"\s+", " ", folded).strip()


def contains_fact(answer: str, fact: str) -> bool:
    """Whole-token containment, so '60' does not match '600' and '1' does not match '1.5'."""
    pattern = rf"(?<![\w.]){re.escape(normalize(fact))}(?![\w]|\.\d)"
    return re.search(pattern, normalize(strip_citations(answer))) is not None


def has_required_facts(answer: str, facts: list[list[str]]) -> bool:
    return bool(facts) and all(any(contains_fact(answer, alt) for alt in alts) for alts in facts)


def is_abstention(answer: str) -> bool:
    return _ABSTENTION.search(normalize(answer)) is not None


def _citation_ids(match: re.Match[str]) -> list[str]:
    body = match.group(1) or match.group(2)
    return [part.split("|")[0].strip() for part in re.split(r"[,;]", body)]


def cited_doc_ids(answer: str) -> set[str]:
    folded = unicodedata.normalize("NFKC", answer).translate(_DASHES)
    return {doc_id for m in _CITATION.finditer(folded) for doc_id in _citation_ids(m)}


def strip_citations(answer: str) -> str:
    """Remove bracketed IDs so that a digit inside `[limits-02]` never counts as a fact."""
    return _CITATION.sub(" ", answer)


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
            if opening is None:
                return None
            ok = opening.group(1) == normalize(item.reference_answer)
            return float(ok), "Yes/no answer compared with the reference."
        if found and not abstained:
            return 1.0, "Contains every required fact."
    return None
