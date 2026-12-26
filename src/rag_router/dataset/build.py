"""Compile the benchmark corpus and query set from the reviewed source files."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from rag_router.dataset.hotpot import fetch_records, to_documents, to_items
from rag_router.dataset.schemas import BenchmarkItem, HotpotRecord, QueryKind
from rag_router.dataset.split import assign_splits, content_id
from rag_router.jsonl import read_jsonl, write_jsonl
from rag_router.schemas import Document

HOTPOT_COUNT = 56
# v1 is the published prototype and is never written to again. New labels go to v2.
RunName = Literal["v1", "v2"]
RUN_DIRS: dict[RunName, str] = {"v1": "live", "v2": "v2"}
ROW_KINDS = {
    "C": QueryKind.CHITCHAT,
    "E": QueryKind.FAQ,
    "M": QueryKind.SINGLE_DOC,
    "X": QueryKind.MULTI_DOC,
    "R": QueryKind.REASONING,
    "U": QueryKind.UNANSWERABLE,
}


@dataclass(frozen=True)
class BenchmarkPaths:
    """Where every benchmark artifact lives, relative to one root directory."""

    root: Path = field(default_factory=lambda: Path("data/benchmark"))

    @property
    def nexus_docs(self) -> Path:
        return self.root / "sources" / "nexus_extension.jsonl"

    @property
    def nexus_queries(self) -> Path:
        return self.root / "sources" / "nexus_queries.txt"

    @property
    def nexus_hard_queries(self) -> Path:
        """Questions added after the first labels, reported as their own source."""
        return self.root / "sources" / "nexus_hard_queries.txt"

    @property
    def hotpot_subset(self) -> Path:
        return self.root / "sources" / "hotpot_subset.jsonl"

    @property
    def corpus(self) -> Path:
        return self.root / "corpus.jsonl"

    @property
    def queries(self) -> Path:
        return self.root / "queries.jsonl"

    def results(self, run: RunName = "v1", *, dry_run: bool = False) -> Path:
        base = self.root / "results"
        return base if dry_run or run == "v1" else base / run

    def runs(self, run: RunName = "v1", *, dry_run: bool = False) -> Path:
        """Dry runs never share a directory with real answers, nor one live run with another."""
        return self.root / "runs" / ("dry-run" if dry_run else RUN_DIRS[run])


def parse_nexus_queries(
    text: str, *, source: Literal["nexus", "nexus-hard"] = "nexus"
) -> list[BenchmarkItem]:
    """Parse the pipe-delimited query source (format documented at the top of the file)."""
    items: list[BenchmarkItem] = []
    doc_id = ""
    for line_no, raw in enumerate(text.splitlines(), start=1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("@"):
            doc_id = line[1:]
            continue
        code, *cols = line.split("|")
        expected = {"C": 2, "U": 2, "E": 4, "M": 3, "X": 3, "R": 4}
        if code not in expected or len(cols) != expected[code]:
            raise ValueError(f"Malformed benchmark row on line {line_no}: {line!r}")

        kind = ROW_KINDS[code]
        gold: list[str] = []
        facts: list[list[str]] = []
        if code in ("C", "U"):
            query, reference = cols
            group = f"{kind.value}:{query}"
        elif code in ("X", "R"):
            gold = cols[0].split(",")
            query, reference = cols[1:3]
            group = "multi:" + "+".join(sorted(gold))
        else:
            gold = [doc_id]
            query, reference = cols[1:3]
            group = f"{doc_id}:p{cols[0]}"
        if code in ("E", "R"):
            facts = [alt.split("~") for alt in cols[3].split(";")]

        items.append(
            BenchmarkItem(
                query_id=f"{kind.value.replace('_', '-')}-{content_id(query)}",
                query=query,
                kind=kind,
                difficulty_bucket=kind.bucket,
                source=source,
                reference_answer=reference,
                required_facts=facts,
                gold_doc_ids=gold,
                is_unanswerable=kind is QueryKind.UNANSWERABLE,
                group_id=group,
            )
        )
    return items


def build_benchmark(
    paths: BenchmarkPaths, *, base_corpus: Path, refresh_hotpot: bool = False
) -> tuple[list[Document], list[BenchmarkItem]]:
    """Write `corpus.jsonl` and `queries.jsonl`; only `refresh_hotpot` uses the network."""
    if refresh_hotpot or not paths.hotpot_subset.exists():
        write_jsonl(paths.hotpot_subset, fetch_records(HOTPOT_COUNT))
    hotpot = read_jsonl(paths.hotpot_subset, HotpotRecord)

    docs = [
        *read_jsonl(base_corpus, Document),
        *read_jsonl(paths.nexus_docs, Document),
        *to_documents(hotpot),
    ]
    original = [
        *parse_nexus_queries(paths.nexus_queries.read_text(encoding="utf-8")),
        *to_items(hotpot),
    ]
    hard = parse_nexus_queries(
        paths.nexus_hard_queries.read_text(encoding="utf-8"), source="nexus-hard"
    )
    items = [*original, *hard]

    doc_ids = [d.doc_id for d in docs]
    if len(set(doc_ids)) != len(doc_ids):
        raise ValueError("Duplicate doc_id in benchmark corpus")
    if len({i.query.lower() for i in items}) != len(items):
        raise ValueError("Duplicate query in benchmark")
    missing = {g for i in items for g in i.gold_doc_ids} - set(doc_ids)
    if missing:
        raise ValueError(f"Gold documents missing from corpus: {sorted(missing)}")

    # The original split is settled first, so the later additions can never move a labeled query
    original = assign_splits(original)
    items = assign_splits(items, fixed={i.group_id: i.split for i in original})
    write_jsonl(paths.corpus, docs)
    write_jsonl(paths.queries, items)
    return docs, items
