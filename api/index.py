"""Vercel entrypoint: serves the FastAPI gateway as a single Python function."""

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# Only /tmp is writable on Vercel, and TF-IDF keeps the bundle under the size limit.
os.environ.setdefault("EMBEDDING_BACKEND", "tfidf")
os.environ.setdefault("CORPUS_PATH", str(ROOT / "data/sample_corpus/corpus.jsonl"))
os.environ.setdefault("MODELS_DIR", str(ROOT / "data/models"))
os.environ.setdefault("VECTOR_INDEX_DIR", "/tmp/index")
os.environ.setdefault("COST_LOG_PATH", "/tmp/cost_log.jsonl")

from rag_router.api import app

__all__ = ["app"]
