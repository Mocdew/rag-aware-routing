"""Pluggable L2-normalized embedding backends (FastEmbed ONNX, OpenRouter API, TF-IDF)."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol

import httpx
import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def _l2_normalize(matrix: np.ndarray) -> np.ndarray:
    arr = np.asarray(matrix, dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms > 1e-12, norms, 1.0)
    return (arr / norms).astype(np.float32)


class Embedder(Protocol):
    """Common interface for document and query embedding models."""

    @property
    def backend_name(self) -> str: ...

    @property
    def dimension(self) -> int: ...

    def embed_documents(self, texts: list[str]) -> np.ndarray: ...

    def embed_query(self, text: str) -> np.ndarray: ...

    def save_state(self, directory: Path) -> None: ...

    def load_state(self, directory: Path) -> None: ...


class FastEmbedder:
    """Local CPU ONNX embeddings via FastEmbed (default: BAAI/bge-small-en-v1.5)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5") -> None:
        from fastembed import TextEmbedding

        self.model_name = model_name
        self._model = TextEmbedding(model_name=model_name)
        probe = next(iter(self._model.embed(["dimension probe"])))
        self._dim = len(probe)

    @property
    def backend_name(self) -> str:
        return f"fastembed:{self.model_name}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self._dim), dtype=np.float32)
        prefixed = [f"passage: {t}" for t in texts]
        vecs = np.vstack(list(self._model.embed(prefixed)))
        return _l2_normalize(vecs)

    def embed_query(self, text: str) -> np.ndarray:
        vec = next(iter(self._model.embed([f"query: {text}"])))
        return _l2_normalize(vec)[0]

    def save_state(self, directory: Path) -> None:
        return None

    def load_state(self, directory: Path) -> None:
        return None


class OpenRouterEmbedder:
    """Hosted embeddings via OpenRouter's /api/v1/embeddings endpoint."""

    def __init__(
        self,
        api_key: str,
        model_name: str = "nvidia/nemotron-3.5-embed-1b",
        base_url: str = "https://openrouter.ai/api/v1/embeddings",
    ) -> None:
        if not api_key:
            raise ValueError("OpenRouterEmbedder requires OPENROUTER_API_KEY")
        self.api_key = api_key
        self.model_name = model_name
        self.base_url = base_url
        self._dim: int | None = None

    @property
    def backend_name(self) -> str:
        return f"openrouter:{self.model_name}"

    @property
    def dimension(self) -> int:
        if self._dim is None:
            vec = self.embed_query("dimension probe")
            self._dim = int(vec.shape[0])
        return self._dim

    def _request_embeddings(self, inputs: list[str]) -> np.ndarray:
        resp = httpx.post(
            self.base_url,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={"model": self.model_name, "input": inputs},
            timeout=30.0,
        )
        resp.raise_for_status()
        payload = resp.json()
        rows = sorted(payload["data"], key=lambda item: item["index"])
        vecs = np.asarray([row["embedding"] for row in rows], dtype=np.float32)
        self._dim = int(vecs.shape[1])
        return _l2_normalize(vecs)

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dimension), dtype=np.float32)
        return self._request_embeddings(texts)

    def embed_query(self, text: str) -> np.ndarray:
        return self._request_embeddings([text])[0]

    def save_state(self, directory: Path) -> None:
        return None

    def load_state(self, directory: Path) -> None:
        return None


class TfidfEmbedder:
    """Zero-network lexical embedder using L2-normalized word and bigram TF-IDF vectors.

    Ideal for deterministic unit tests and air-gapped environments.
    """

    STATE_FILE = "tfidf_vectorizer.joblib"

    def __init__(self, max_features: int = 2048) -> None:
        self.max_features = max_features
        self._vectorizer = TfidfVectorizer(
            max_features=max_features,
            ngram_range=(1, 2),
            stop_words="english",
            sublinear_tf=True,
        )
        self._fitted = False
        self._dim = 0

    @property
    def backend_name(self) -> str:
        return f"tfidf:{self.max_features}"

    @property
    def dimension(self) -> int:
        return self._dim

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        if not texts:
            raise ValueError("TfidfEmbedder cannot fit on an empty document list")
        mat = self._vectorizer.fit_transform(texts).toarray().astype(np.float32)
        self._fitted = True
        self._dim = int(mat.shape[1])
        return _l2_normalize(mat)

    def embed_query(self, text: str) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfEmbedder must be fitted or loaded before querying")
        vec = self._vectorizer.transform([text]).toarray().astype(np.float32)
        return _l2_normalize(vec)[0]

    def save_state(self, directory: Path) -> None:
        if self._fitted:
            directory.mkdir(parents=True, exist_ok=True)
            joblib.dump(self._vectorizer, directory / self.STATE_FILE)

    def load_state(self, directory: Path) -> None:
        path = directory / self.STATE_FILE
        if path.exists():
            self._vectorizer = joblib.load(path)
            self._fitted = True
            self._dim = len(self._vectorizer.vocabulary_)


def build_embedder(
    backend: str,
    model_name: str = "BAAI/bge-small-en-v1.5",
    openrouter_api_key: str | None = None,
) -> Embedder:
    """Factory returning the configured Embedder instance."""
    key = backend.lower().strip()
    if key == "fastembed":
        return FastEmbedder(model_name=model_name)
    if key == "openrouter":
        return OpenRouterEmbedder(api_key=openrouter_api_key or "", model_name=model_name)
    if key == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unsupported embedding backend '{backend}'. Choose fastembed, openrouter, or tfidf.")
