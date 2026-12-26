"""Cheap -> mid -> top escalation driven by a post-generation answer check."""

from rag_router.cascade.checker import check_answer
from rag_router.cascade.engine import DEFAULT_CASCADE_THRESHOLD, run_cascade
from rag_router.cascade.schemas import AnswerCheck, CascadeResult, CascadeStep

__all__ = [
    "DEFAULT_CASCADE_THRESHOLD",
    "AnswerCheck",
    "CascadeResult",
    "CascadeStep",
    "check_answer",
    "run_cascade",
]
