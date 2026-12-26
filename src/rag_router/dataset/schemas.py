"""Typed records for the routing benchmark."""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


class DifficultyBucket(str, Enum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class QueryKind(str, Enum):
    """Finer-grained origin of a query; determines how its answers are checked."""

    CHITCHAT = "chitchat"
    FAQ = "faq"
    SINGLE_DOC = "single_doc"
    MULTI_DOC = "multi_doc"
    REASONING = "reasoning"
    HOTPOT = "hotpot"
    UNANSWERABLE = "unanswerable"

    @property
    def bucket(self) -> DifficultyBucket:
        if self in (QueryKind.CHITCHAT, QueryKind.FAQ):
            return DifficultyBucket.EASY
        if self is QueryKind.SINGLE_DOC:
            return DifficultyBucket.MEDIUM
        return DifficultyBucket.HARD


class BenchmarkItem(BaseModel):
    """One benchmark query with its reference answer and split assignment."""

    query_id: str
    query: str
    kind: QueryKind
    difficulty_bucket: DifficultyBucket
    source: Literal["nexus", "nexus-hard", "hotpotqa"]
    reference_answer: str
    required_facts: list[list[str]] = Field(
        default_factory=list,
        description="Every inner list must be satisfied by at least one of its alternatives.",
    )
    gold_doc_ids: list[str] = Field(default_factory=list)
    is_unanswerable: bool = False
    group_id: str = Field(description="Queries in one group never straddle the train/test split.")
    split: Literal["train", "test"] = "train"


class HotpotRecord(BaseModel):
    """A HotpotQA distractor item reduced to the fields the benchmark needs."""

    id: str
    question: str
    answer: str
    type: Literal["bridge", "comparison"]
    supporting_titles: list[str]
    passages: dict[str, str] = Field(description="Passage title -> text (gold and distractors).")
