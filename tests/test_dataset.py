"""Benchmark compilation, HotpotQA conversion, splitting and JSONL recovery."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from rag_router.dataset import BenchmarkItem, BenchmarkPaths, QueryKind, build_benchmark
from rag_router.dataset.build import parse_nexus_queries
from rag_router.dataset.hotpot import passage_doc_id, select_records
from rag_router.dataset.schemas import HotpotRecord
from rag_router.dataset.split import interleaved_order
from rag_router.jsonl import append_jsonl, read_jsonl
from rag_router.schemas import Document

REPO = Path(__file__).resolve().parents[1]
BENCHMARK = REPO / "data" / "benchmark"


@pytest.fixture(scope="module")
def items() -> list[BenchmarkItem]:
    return read_jsonl(BENCHMARK / "queries.jsonl", BenchmarkItem)


def test_committed_benchmark_matches_its_sources(tmp_path: Path) -> None:
    (tmp_path / "sources").symlink_to(BENCHMARK / "sources")
    paths = BenchmarkPaths(root=tmp_path)
    build_benchmark(paths, base_corpus=REPO / "data" / "sample_corpus" / "corpus.jsonl")
    assert paths.queries.read_bytes() == (BENCHMARK / "queries.jsonl").read_bytes()
    assert paths.corpus.read_bytes() == (BENCHMARK / "corpus.jsonl").read_bytes()


def test_benchmark_size_balance_and_split(items: list[BenchmarkItem]) -> None:
    assert Counter(i.difficulty_bucket.value for i in items) == {
        "easy": 108,
        "medium": 126,
        "hard": 233,
    }
    for kind in QueryKind:
        rows = [i for i in items if i.kind is kind]
        test_share = sum(i.split == "test" for i in rows) / len(rows)
        assert test_share == pytest.approx(0.3, abs=0.03)
    train = {i.group_id for i in items if i.split == "train"}
    assert not train & {i.group_id for i in items if i.split == "test"}


def test_labeling_order_keeps_prefixes_balanced(items: list[BenchmarkItem]) -> None:
    prefix = interleaved_order(items)[:36]
    counts = Counter(i.difficulty_bucket.value for i in prefix)
    shares = Counter(i.difficulty_bucket.value for i in items)
    for bucket, total in shares.items():
        assert counts[bucket] == pytest.approx(36 * total / len(items), abs=2.5)
    assert 8 <= sum(i.split == "test" for i in prefix) <= 13


def test_parse_queries_reads_fact_alternatives_and_rejects_bad_rows() -> None:
    parsed = parse_nexus_queries("@doc-1\nE|2|How long?|7 to 9 days.|7~seven;9\n")
    assert parsed[0].required_facts == [["7", "seven"], ["9"]]
    assert parsed[0].group_id == "doc-1:p2"
    with pytest.raises(ValueError, match="line 1"):
        parse_nexus_queries("E|missing columns")


def test_hotpot_selection_balances_types_and_skips_long_answers() -> None:
    def record(idx: int, kind: str, answer: str = "short") -> HotpotRecord:
        return HotpotRecord(
            id=str(idx),
            question=f"q{idx}",
            answer=answer,
            type=kind,
            supporting_titles=[f"T{idx}"],
            passages={f"T{idx}": "text"},
        )

    pool = [
        record(0, "bridge", "one two three four five six"),
        record(1, "bridge"),
        record(2, "bridge"),
        record(3, "comparison"),
    ]
    assert [r.id for r in select_records(pool, 2)] == ["1", "3"]
    with pytest.raises(ValueError, match="Not enough"):
        select_records(pool, 4)
    assert passage_doc_id("Ed Wood (film)") == "hp-ed-wood-film"


def test_append_repairs_a_line_cut_off_by_an_interruption(tmp_path: Path) -> None:
    path = tmp_path / "rows.jsonl"
    first, second = parse_nexus_queries("C|Hi|Hello.\nC|Bye|Goodbye.")
    append_jsonl(path, first)
    with path.open("a") as fh:
        fh.write('{"query_id": "chit')
    assert read_jsonl(path, BenchmarkItem, skip_partial_tail=True) == [first]
    append_jsonl(path, second)
    assert read_jsonl(path, BenchmarkItem) == [first, second]


def test_unicode_line_separators_stay_inside_one_row(tmp_path: Path) -> None:
    """JSON leaves these characters unescaped, and `str.splitlines` breaks on them."""
    path = tmp_path / "rows.jsonl"
    doc = Document(doc_id="a", title="t", text="one\u2028two\u2029three\u0085four")
    append_jsonl(path, doc)
    append_jsonl(path, doc)
    assert read_jsonl(path, Document) == [doc, doc]
