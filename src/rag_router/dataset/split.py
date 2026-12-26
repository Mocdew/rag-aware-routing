"""Deterministic grouped, stratified train/test split and labeling order."""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from collections.abc import Mapping

from rag_router.dataset.schemas import BenchmarkItem


def stable_hash(*parts: object) -> int:
    """Process-independent hash (the built-in `hash` is salted per run)."""
    return int(hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:16], 16)


def content_id(text: str) -> str:
    """Short ID that stays the same when other benchmark rows are added, removed or moved."""
    return f"{stable_hash(text):016x}"[:8]


def assign_splits(
    items: list[BenchmarkItem],
    *,
    test_fraction: float = 0.3,
    seed: int = 13,
    fixed: Mapping[str, str] | None = None,
) -> list[BenchmarkItem]:
    """Assign whole groups to test until each query kind reaches its test quota.

    Groups in `fixed` keep the split given there, and their queries count toward the quota.
    """
    fixed = fixed or {}
    groups: dict[str, list[BenchmarkItem]] = defaultdict(list)
    for item in items:
        groups[item.group_id].append(item)

    totals = Counter(item.kind for item in items)
    room = {kind: round(n * test_fraction) for kind, n in totals.items()}
    test_groups = {gid for gid in groups if fixed.get(gid) == "test"}
    for gid in test_groups:
        for item in groups[gid]:
            room[item.kind] -= 1
    for gid in sorted(groups.keys() - fixed.keys(), key=lambda g: stable_hash(seed, g)):
        need = Counter(item.kind for item in groups[gid])
        if all(room[kind] >= n for kind, n in need.items()):
            test_groups.add(gid)
            for kind, n in need.items():
                room[kind] -= n

    return [
        item.model_copy(update={"split": "test" if item.group_id in test_groups else "train"})
        for item in items
    ]


def interleaved_order(items: list[BenchmarkItem], *, seed: int = 13) -> list[BenchmarkItem]:
    """Order items so that every prefix has roughly the full benchmark's mix of kind and split."""
    strata: dict[tuple[str, str], list[BenchmarkItem]] = defaultdict(list)
    for item in sorted(items, key=lambda i: stable_hash(seed, i.query_id)):
        strata[(item.kind.value, item.split)].append(item)
    keyed = [
        ((pos + 0.5) / len(rows), stratum, item)
        for stratum, rows in strata.items()
        for pos, item in enumerate(rows)
    ]
    return [item for _, _, item in sorted(keyed, key=lambda k: (k[0], k[1]))]
