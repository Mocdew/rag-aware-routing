"""Reference-free confidence check that decides whether a cascade answer is good enough."""

from __future__ import annotations

import hashlib
import math
import re

from rag_router.answer_text import cited_doc_ids, is_abstention, normalize, strip_citations
from rag_router.cascade.schemas import AnswerCheck
from rag_router.schemas import GenerationResult, ScoredChunk

TRUNCATED_CONFIDENCE = 0.1
CHITCHAT_CONFIDENCE = 0.95
PLAUSIBLE_ABSTENTION_CONFIDENCE = 0.75
DOUBTFUL_ABSTENTION_CONFIDENCE = 0.4
MAX_CHITCHAT_WORDS = 10
MAX_ABSTENTION_WORDS = 120
WEAK_QUERY_COVERAGE = 0.6  # Below this the retrieved text barely mentions what was asked

# A grounded answer starts at 1.0 and is multiplied down by each weakness
INVENTED_CITATION_FACTOR = 0.4
UNCITED_FACTOR = 0.65
STATED_GAP_FACTOR = 0.65
MIN_NUMBER_FACTOR = 0.4
MIN_WORDING_FACTOR = 0.6
NOTABLE_FACTOR = 0.8  # Only weaker factors than this are named as the main cause

# Not shared with `routers.rules`: importing that package loads scikit-learn
_CHITCHAT = re.compile(
    r"\W*(?:hi|hello|hey|good (?:morning|afternoon|evening)|thanks|thank you|bye|goodbye|"
    r"see you|cheers|nice to meet you)\b"
)
_WORD = re.compile(r"[^\W\d_][\w'-]{3,}")
_NUMBER = re.compile(r"\d+(?:\.\d+)?")
_LIST_MARKER = re.compile(r"^\W*\d+[.)]\s")
_DIGIT_GROUP = re.compile(r"(?<=\d)(?:\{,\}|[\u00a0\u2009\u202f])(?=\d{3})")
_CALCULATION = re.compile(r"[=≈×÷]|\\times|\\frac|% of|\d\s*[-+*/]\s*\$?\d")
_DOC_ID = re.compile(r"(?=.*[a-z])[\w.]+(?:-[\w.]+)+", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s")
_SOURCE_WORD = re.compile(
    r"\b(?:context|passages?|documents?|documentation|information|sources?)\b"
)


def _simulated_check(query: str, generation: GenerationResult) -> AnswerCheck:
    """Dry-run answers have no content to check, so draw a repeatable made-up confidence."""
    digest = hashlib.sha256(f"{query}|{generation.tier.value}".encode()).digest()
    roll = int.from_bytes(digest[:4], "big") / 2**32
    return AnswerCheck(confidence=round(roll, 4), reason="Simulated confidence (dry run).")


def _clean(text: str) -> str:
    return normalize(strip_citations(_DIGIT_GROUP.sub("", text)))


def _words(text: str) -> set[str]:
    return set(_WORD.findall(text))


def _share_in(items: set[str], source: set[str]) -> float:
    return len(items & source) / len(items) if items else 1.0


def _number_support(answer: str, source: str) -> float:
    """Share of numbers found in the source or on a line that shows a calculation."""
    known = set(_NUMBER.findall(source))
    numbers: set[str] = set()
    for line in answer.splitlines():
        cleaned = _clean(_LIST_MARKER.sub("", line))
        found = set(_NUMBER.findall(cleaned))
        numbers |= found
        if _CALCULATION.search(cleaned):
            known |= found
    return _share_in(numbers, known)


def _is_chitchat(query: str) -> bool:
    text = normalize(query)
    return len(text.split()) <= MAX_CHITCHAT_WORDS and _CHITCHAT.match(text) is not None


def _states_gap(sentence: str) -> bool:
    return is_abstention(sentence) and _SOURCE_WORD.search(sentence) is not None


def _abstention_check(query: str, source: str) -> AnswerCheck:
    """Declining is plausible when retrieval missed the topic, doubtful when it did not."""
    coverage = _share_in(_words(normalize(query)), _words(source))
    if coverage < WEAK_QUERY_COVERAGE:
        confidence = PLAUSIBLE_ABSTENTION_CONFIDENCE
        reason = "Declined to answer, and the retrieved text looks off-topic."
    else:
        confidence = DOUBTFUL_ABSTENTION_CONFIDENCE
        reason = "Declined to answer although the retrieved text looks relevant."
    signals = {"abstained": 1.0, "query_coverage": round(coverage, 4)}
    return AnswerCheck(confidence=confidence, signals=signals, reason=reason)


def _support_check(query: str, answer: str, source: str, retrieved_ids: set[str]) -> AnswerCheck:
    cited = cited_doc_ids(answer)
    valid = cited & retrieved_ids
    # Brackets also hold LaTeX and plain remarks, so only ID-shaped text counts as invented
    invented = {doc_id for doc_id in cited - retrieved_ids if _DOC_ID.fullmatch(doc_id)}
    cleaned = _clean(answer)
    known = f"{source} {_clean(query)}"
    numbers = _number_support(answer, known)
    wording = _share_in(_words(cleaned), _words(known))
    gap = any(_states_gap(sentence) for sentence in _SENTENCE_END.split(cleaned))

    if invented:
        citation = (INVENTED_CITATION_FACTOR, "Cites a source that was not retrieved.")
    else:
        citation = (1.0 if valid else UNCITED_FACTOR, "Cites none of the retrieved sources.")
    number_factor = MIN_NUMBER_FACTOR + (1 - MIN_NUMBER_FACTOR) * numbers
    wording_factor = MIN_WORDING_FACTOR + (1 - MIN_WORDING_FACTOR) * wording
    factors = [
        citation,
        (STATED_GAP_FACTOR if gap else 1.0, "Says the sources leave part of the question open."),
        (number_factor, "Contains numbers that are not in the sources."),
        (wording_factor, "Much of the wording is not in the sources."),
    ]
    weakest, cause = min(factors)
    return AnswerCheck(
        confidence=round(math.prod(factor for factor, _ in factors), 4),
        signals={
            "valid_citations": float(len(valid)),
            "invented_citations": float(len(invented)),
            "number_support": round(numbers, 4),
            "word_support": round(wording, 4),
            "stated_gap": float(gap),
        },
        reason=cause if weakest < NOTABLE_FACTOR else "Supported by the retrieved sources.",
    )


def check_answer(
    query: str, chunks: list[ScoredChunk], generation: GenerationResult
) -> AnswerCheck:
    """Score how well retrieved text supports the answer; wrong reasoning goes unnoticed."""
    if generation.dry_run:
        return _simulated_check(query, generation)

    answer = _clean(generation.text)
    if not answer:
        return AnswerCheck(confidence=0.0, reason="The answer is empty.")
    if generation.finish_reason == "length":
        return AnswerCheck(
            confidence=TRUNCATED_CONFIDENCE,
            signals={"truncated": 1.0},
            reason="The answer was cut off at the token limit.",
        )

    cited = cited_doc_ids(generation.text)
    if _is_chitchat(query) and not cited and not _NUMBER.search(answer):
        return AnswerCheck(
            confidence=CHITCHAT_CONFIDENCE, reason="Small talk that needs no sources."
        )

    source = _clean("\n".join(f"{c.chunk.title}\n{c.chunk.text}" for c in chunks))
    opening = _SENTENCE_END.split(answer)[0]
    declined = _states_gap(opening) or (is_abstention(answer) and not cited)
    if declined and len(answer.split()) <= MAX_ABSTENTION_WORDS:
        return _abstention_check(query, source)
    return _support_check(query, generation.text, source, {c.chunk.doc_id for c in chunks})
