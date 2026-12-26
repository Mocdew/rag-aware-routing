"""Offline evaluation of routing policies on cached completions."""

from rag_router.eval.frontier import build_frontier, save_frontier
from rag_router.eval.frontier_schemas import FrontierPoint, FrontierReport
from rag_router.eval.policies import join_labels, to_training_examples
from rag_router.eval.report import BenchmarkReport, build_report, save_report

__all__ = [
    "BenchmarkReport",
    "FrontierPoint",
    "FrontierReport",
    "build_frontier",
    "build_report",
    "join_labels",
    "save_frontier",
    "save_report",
    "to_training_examples",
]
