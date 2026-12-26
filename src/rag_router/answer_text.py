"""Text helpers shared by benchmark scoring and the runtime cascade checker.

Kept free of heavy imports: the serverless API uses these and cannot bundle LiteLLM.
"""

from __future__ import annotations

import re
import unicodedata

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


def normalize(text: str) -> str:
    """Lowercase and fold the typographic variants that models use around numbers and names."""
    folded = unicodedata.normalize("NFKC", text).translate(_DASHES).translate(_QUOTES).lower()
    folded = re.sub(r"[*`]", "", folded)
    folded = re.sub(r"(?<=\d),(?=\d{3}\b)", "", folded)
    return re.sub(r"\s+", " ", folded).strip()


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
