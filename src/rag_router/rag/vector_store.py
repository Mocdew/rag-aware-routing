"""FAISS cosine-similarity vector store with JSONL chunk metadata persistence."""

from __future__ import annotations

import json
import os
from pathlib import Path

# Prevent macOS Apple Silicon OpenMP spinlock contention when FAISS coexists with sklearn/ONNX
os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ.setdefault("OMP_NUM_THREADS", "1")

import faiss
import numpy as np

from rag_router.schemas import DocumentChunk, ScoredChunk


class FAISSVectorStore:
    """Exact inner-product (cosine similarity on L2-normalized vectors) FAISS index."""

    INDEX_FILE = "index.faiss"
    CHUNKS_FILE = "chunks.jsonl"
    MANIFEST_FILE = "manifest.json"

    def __init__(self, dimension: int, embedder_name: str = "unknown") -> None:
        if dimension <= 0:
            raise ValueError("Vector dimension must be positive")
        self.dimension = dimension
        self.embedder_name = embedder_name
        self._index = faiss.IndexFlatIP(dimension)
        self._chunks: list[DocumentChunk] = []

    @property
    def size(self) -> int:
        return len(self._chunks)

    def add(self, chunks: list[DocumentChunk], vectors: np.ndarray) -> None:
        if len(chunks) != vectors.shape[0]:
            raise ValueError(
                f"Chunk count ({len(chunks)}) does not match vector rows ({vectors.shape[0]})"
            )
        if vectors.shape[1] != self.dimension:
            raise ValueError(
                f"Vector dim ({vectors.shape[1]}) does not match index dim ({self.dimension})"
            )
        mat = np.ascontiguousarray(vectors, dtype=np.float32)
        self._index.add(mat)
        self._chunks.extend(chunks)

    def search(self, query_vector: np.ndarray, top_k: int = 5) -> list[ScoredChunk]:
        if self.size == 0:
            return []
        k = max(1, min(top_k, self.size))
        q = np.ascontiguousarray(query_vector.reshape(1, -1), dtype=np.float32)
        scores, indices = self._index.search(q, k)

        results: list[ScoredChunk] = []
        for rank_idx, (score, chunk_idx) in enumerate(
            zip(scores[0].tolist(), indices[0].tolist(), strict=False),
            start=1,
        ):
            if chunk_idx < 0 or chunk_idx >= len(self._chunks):
                continue
            results.append(
                ScoredChunk(
                    chunk=self._chunks[chunk_idx],
                    score=float(score),
                    rank=rank_idx,
                )
            )
        return results

    def save(self, directory: Path | str) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(out_dir / self.INDEX_FILE))

        with (out_dir / self.CHUNKS_FILE).open("w", encoding="utf-8") as fh:
            for chunk in self._chunks:
                fh.write(chunk.model_dump_json() + "\n")

        manifest = {
            "dimension": self.dimension,
            "chunk_count": self.size,
            "embedder_name": self.embedder_name,
        }
        (out_dir / self.MANIFEST_FILE).write_text(
            json.dumps(manifest, indent=2), encoding="utf-8"
        )
        return out_dir

    @classmethod
    def load(cls, directory: Path | str) -> FAISSVectorStore:
        in_dir = Path(directory)
        manifest_path = in_dir / cls.MANIFEST_FILE
        index_path = in_dir / cls.INDEX_FILE
        chunks_path = in_dir / cls.CHUNKS_FILE

        if not (manifest_path.exists() and index_path.exists() and chunks_path.exists()):
            raise FileNotFoundError(
                f"Vector index not found in '{in_dir}'. Run `rag-router ingest` first."
            )

        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        store = cls(
            dimension=int(manifest["dimension"]),
            embedder_name=str(manifest.get("embedder_name", "unknown")),
        )
        store._index = faiss.read_index(str(index_path))

        chunks: list[DocumentChunk] = []
        with chunks_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                raw = line.strip()
                if raw:
                    chunks.append(DocumentChunk.model_validate_json(raw))
        store._chunks = chunks
        return store
