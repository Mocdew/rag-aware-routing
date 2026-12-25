"""Fetch a small, fixed HotpotQA distractor subset and convert it to benchmark items.

HotpotQA (Yang et al., 2018) is distributed under CC BY-SA 4.0. The selected subset is saved to
`data/benchmark/sources/`, so normal builds never touch the network.
"""

from __future__ import annotations

import re

import httpx

from rag_router.dataset.schemas import BenchmarkItem, HotpotRecord, QueryKind
from rag_router.schemas import Document

ROWS_URL = "https://datasets-server.huggingface.co/rows"
DATASET = "hotpotqa/hotpot_qa"
PAGE_SIZE = 100
MAX_ANSWER_WORDS = 5


def passage_doc_id(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return f"hp-{slug or 'untitled'}"


def _parse_row(row: dict) -> HotpotRecord:
    ctx = row["context"]
    return HotpotRecord(
        id=row["id"],
        question=row["question"].strip(),
        answer=row["answer"].strip(),
        type=row["type"],
        supporting_titles=sorted(set(row["supporting_facts"]["title"])),
        passages={
            title: "".join(sentences).strip()
            for title, sentences in zip(ctx["title"], ctx["sentences"], strict=True)
        },
    )


def select_records(records: list[HotpotRecord], count: int) -> list[HotpotRecord]:
    """Take the first `count` short-answer items, half bridge and half comparison."""
    quota = {"bridge": count - count // 2, "comparison": count // 2}
    text_by_doc: dict[str, str] = {}
    chosen: list[HotpotRecord] = []
    for rec in records:
        if quota[rec.type] == 0 or len(rec.answer.split()) > MAX_ANSWER_WORDS:
            continue
        if not set(rec.supporting_titles) <= set(rec.passages) or not all(rec.passages.values()):
            continue
        docs = {passage_doc_id(t): text for t, text in rec.passages.items()}
        # Skip items whose passages collide with a different text under the same document ID
        if len(docs) != len(rec.passages) or any(
            text_by_doc.get(d, text) != text for d, text in docs.items()
        ):
            continue
        text_by_doc.update(docs)
        quota[rec.type] -= 1
        chosen.append(rec)
    if any(quota.values()):
        raise ValueError(f"Not enough HotpotQA items fetched; still missing {quota}")
    return chosen


def fetch_records(count: int, *, pages: int = 5) -> list[HotpotRecord]:
    """Download the first `pages` pages of the validation split and select `count` items."""
    records: list[HotpotRecord] = []
    with httpx.Client(timeout=60.0) as client:
        for page in range(pages):
            resp = client.get(
                ROWS_URL,
                params={
                    "dataset": DATASET,
                    "config": "distractor",
                    "split": "validation",
                    "offset": page * PAGE_SIZE,
                    "length": PAGE_SIZE,
                },
            )
            resp.raise_for_status()
            records.extend(_parse_row(entry["row"]) for entry in resp.json()["rows"])
    return select_records(records, count)


def to_documents(records: list[HotpotRecord]) -> list[Document]:
    docs: dict[str, Document] = {}
    for rec in records:
        for title, text in rec.passages.items():
            doc_id = passage_doc_id(title)
            docs.setdefault(
                doc_id, Document(doc_id=doc_id, title=title, category="hotpotqa", text=text)
            )
    return [docs[k] for k in sorted(docs)]


def to_items(records: list[HotpotRecord]) -> list[BenchmarkItem]:
    kind = QueryKind.HOTPOT
    return [
        BenchmarkItem(
            query_id=f"hotpot-{rec.id[-8:]}",
            query=rec.question,
            kind=kind,
            difficulty_bucket=kind.bucket,
            source="hotpotqa",
            reference_answer=rec.answer,
            required_facts=[[rec.answer]],
            gold_doc_ids=[passage_doc_id(t) for t in rec.supporting_titles],
            group_id=f"hotpot:{rec.id}",
        )
        for rec in records
    ]
