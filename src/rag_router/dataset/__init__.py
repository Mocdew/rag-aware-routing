"""Benchmark corpus, queries and train/test split."""

from rag_router.dataset.build import BenchmarkPaths, build_benchmark
from rag_router.dataset.schemas import BenchmarkItem, DifficultyBucket, QueryKind

__all__ = ["BenchmarkItem", "BenchmarkPaths", "DifficultyBucket", "QueryKind", "build_benchmark"]
