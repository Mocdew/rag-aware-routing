"""End-to-end RAG pipeline: corpus ingestion, retrieval + feature extraction, and tiered answering."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

from rag_router.config import Settings
from rag_router.gateway import TieredGateway
from rag_router.rag.chunker import chunk_documents
from rag_router.rag.embedder import Embedder, build_embedder
from rag_router.rag.features import extract_retrieval_features
from rag_router.rag.vector_store import FAISSVectorStore
from rag_router.routers.base import BaseRouter, FixedTierRouter
from rag_router.schemas import (
    Document,
    GenerationResult,
    ModelTier,
    RetrievalResult,
    ScoredChunk,
)

RAG_SYSTEM_PROMPT = (
    "You are an accurate technical assistant. Answer the user's question using ONLY "
    "the retrieved context passages below. Cite source IDs in brackets like [doc_id] "
    "when referencing facts. If the context does not contain enough information to answer, "
    "state clearly what is missing rather than guessing."
)


@dataclass
class RAGResponse:
    """Combined retrieval, routing decision, and LLM generation telemetry."""

    query: str
    selected_tier: ModelTier
    router_name: str
    routing_reason: str
    retrieval: RetrievalResult
    generation: GenerationResult


def load_corpus_jsonl(path: Path | str) -> list[Document]:
    corpus_file = Path(path)
    if not corpus_file.exists():
        raise FileNotFoundError(f"Corpus file not found: {corpus_file}")
    docs: list[Document] = []
    with corpus_file.open("r", encoding="utf-8") as fh:
        for line in fh:
            raw = line.strip()
            if raw:
                docs.append(Document.model_validate_json(raw))
    return docs


def format_rag_prompt(query: str, chunks: list[ScoredChunk]) -> str:
    if not chunks:
        return f"Context:\n(No relevant documents retrieved.)\n\nQuestion:\n{query}"

    blocks: list[str] = []
    for item in chunks:
        c = item.chunk
        blocks.append(
            f"[{c.doc_id} | {c.title} | score={item.score:.3f}]\n{c.text}"
        )
    joined_context = "\n\n---\n\n".join(blocks)
    return f"Retrieved Context:\n\n{joined_context}\n\nQuestion:\n{query}"


class RAGPipeline:
    """Retrieve-first RAG pipeline exposing retrieval quality signals to the router."""

    def __init__(
        self,
        settings: Settings | None = None,
        embedder: Embedder | None = None,
        vector_store: FAISSVectorStore | None = None,
        gateway: TieredGateway | None = None,
    ) -> None:
        self.settings = settings or Settings()
        self._embedder = embedder
        self.vector_store = vector_store
        self.gateway = gateway or TieredGateway(settings=self.settings)

    @property
    def embedder(self) -> Embedder:
        if self._embedder is None:
            self._embedder = build_embedder(
                backend=self.settings.embedding_backend,
                model_name=self.settings.embedding_model,
                openrouter_api_key=self.settings.openrouter_api_key,
            )
        return self._embedder

    def ingest(
        self,
        corpus_path: Path | str | None = None,
        *,
        persist: bool = True,
    ) -> FAISSVectorStore:
        """Load corpus JSONL, split into overlapping chunks, embed, and index in FAISS."""
        src = Path(corpus_path) if corpus_path is not None else self.settings.corpus_path
        docs = load_corpus_jsonl(src)
        chunks = chunk_documents(
            docs,
            chunk_size_chars=self.settings.chunk_size_chars,
            chunk_overlap_chars=self.settings.chunk_overlap_chars,
        )
        vectors = self.embedder.embed_documents([c.text for c in chunks])
        store = FAISSVectorStore(
            dimension=int(vectors.shape[1]),
            embedder_name=self.embedder.backend_name,
        )
        store.add(chunks, vectors)
        self.vector_store = store

        if persist:
            store.save(self.settings.vector_index_dir)
            self.embedder.save_state(self.settings.vector_index_dir)
        return store

    def ensure_index_loaded(self) -> FAISSVectorStore:
        if self.vector_store is not None:
            return self.vector_store
        index_dir = self.settings.vector_index_dir
        self.embedder.load_state(index_dir)
        self.vector_store = FAISSVectorStore.load(index_dir)
        return self.vector_store

    def retrieve(self, query: str, *, top_k: int | None = None) -> RetrievalResult:
        """Embed query, retrieve top-k chunks, and extract RAG-aware routing features."""
        store = self.ensure_index_loaded()
        k = top_k if top_k is not None else self.settings.default_top_k

        t0 = time.perf_counter()
        q_vec = self.embedder.embed_query(query)
        scored_chunks = store.search(q_vec, top_k=k)
        features = extract_retrieval_features(query, scored_chunks, top_k=k)
        latency_ms = (time.perf_counter() - t0) * 1000.0

        return RetrievalResult(
            query=query,
            chunks=scored_chunks,
            features=features,
            latency_ms=latency_ms,
        )

    def answer(
        self,
        query: str,
        *,
        tier: ModelTier | None = None,
        router: BaseRouter | None = None,
        top_k: int | None = None,
    ) -> RAGResponse:
        """Retrieve first, route on (query, retrieval.features), generate, and log cost."""
        retrieval = self.retrieve(query, top_k=top_k)

        active_router: BaseRouter
        if router is not None:
            active_router = router
        else:
            active_router = FixedTierRouter(tier or ModelTier.CHEAP)

        decision = active_router.route(query, retrieval.features)
        rag_prompt = format_rag_prompt(query, retrieval.chunks)

        generation = self.gateway.generate(
            rag_prompt,
            tier=decision.tier,
            system_prompt=RAG_SYSTEM_PROMPT,
            query_for_log=query,
            router_name=active_router.name,
            rag_latency_ms=retrieval.latency_ms,
            retrieval_features=retrieval.features,
        )

        return RAGResponse(
            query=query,
            selected_tier=decision.tier,
            router_name=active_router.name,
            routing_reason=decision.reason,
            retrieval=retrieval,
            generation=generation,
        )
