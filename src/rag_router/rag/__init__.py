"""RAG package: chunking, embeddings, FAISS vector store, and retrieval quality features."""

from rag_router.rag.embedder import Embedder, build_embedder
from rag_router.rag.features import extract_retrieval_features
from rag_router.rag.pipeline import RAGPipeline, RAGResponse
from rag_router.rag.vector_store import FAISSVectorStore

__all__ = [
    "Embedder",
    "FAISSVectorStore",
    "RAGPipeline",
    "RAGResponse",
    "build_embedder",
    "extract_retrieval_features",
]
