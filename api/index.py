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

# Anyone can open the site, so cap live calls and keep visitors' questions private.
os.environ.setdefault("LIVE_CALLS_PER_VISITOR_PER_HOUR", "20")
os.environ.setdefault("LIVE_CALLS_PER_HOUR", "60")
os.environ.setdefault("EXPOSE_LOGS", "false")
os.environ.setdefault("RAG_ROUTER_CORS_ORIGINS", "https://rag-aware-routing.vercel.app")
# Waiting out a rate limit would run past the function's 60 seconds.
os.environ.setdefault("MAX_RETRIES_ON_RATE_LIMIT", "0")

from rag_router.api import app

__all__ = ["app"]
