from __future__ import annotations

from pathlib import Path
from time import perf_counter
from typing import TYPE_CHECKING, Protocol

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

from backend.app.core.embedding_cache import EmbeddingCache
from backend.app.core.interfaces import (
    RetrievalHit,
    RetrievalResult,
    TraceEvent,
    validate_k,
    validate_query,
)
from backend.app.core.store import ChunkStore


class Encoder(Protocol):
    """Interface implemented by real and fake embedding encoders."""

    def encode(self, texts: list[str]) -> np.ndarray: ...


class SentenceTransformerEncoder:
    """Lazy adapter around a Sentence Transformers embedding model."""

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        device: str | None = None,
    ) -> None:
        self.model_name = model_name
        self.device = device
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            from sentence_transformers import SentenceTransformer

            try:
                # A downloaded model loads without asking the Hugging Face Hub again.
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                    local_files_only=True,
                )
            except OSError:
                self._model = SentenceTransformer(
                    self.model_name,
                    device=self.device,
                )

        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.empty((0, 0), dtype=np.float32)

        vectors = self._get_model().encode(
            texts,
            convert_to_numpy=True,
            normalize_embeddings=True,
            batch_size=16,
            # Embedding a large corpus takes minutes on CPU, so show that it is moving.
            show_progress_bar=len(texts) > 500,
        )

        return np.asarray(vectors, dtype=np.float32)


class DenseRetriever:
    def __init__(
        self,
        store: ChunkStore,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        cache_dir: str | Path = ".cache/embeddings",
        encoder: Encoder | None = None,
        document_prefix: str = "",
        query_prefix: str = "",
        name: str = "dense",
    ) -> None:
        self.store = store
        if not isinstance(name, str) or not name.strip():
            raise ValueError("name must be a non-empty string")

        self.name = name.strip()
        self.model_name = model_name
        self.encoder = encoder or SentenceTransformerEncoder(model_name)
        self.document_prefix = document_prefix
        self.query_prefix = query_prefix
        self.cache = EmbeddingCache(cache_dir)

        self._chunk_ids = [chunk.chunk_id for chunk in store.chunks]
        self._cache_key = self.cache.make_key(
            store.content_hash,
            model_name,
            document_prefix,
        )

        self._document_vectors = self.cache.load(
            self._cache_key,
            self._chunk_ids,
        )

        self.cache_hit = self._document_vectors is not None

        if self._document_vectors is None:
            document_texts = [f"{document_prefix}{text}" for text in store.texts()]
            self._document_vectors = self._normalize(
                self._validate_vectors(
                    self.encoder.encode(document_texts),
                    expected_rows=len(self._chunk_ids),
                )
            )
            self.cache.save(
                self._cache_key,
                self._chunk_ids,
                self._document_vectors,
            )
        else:
            self._document_vectors = self._normalize(
                self._validate_vectors(
                    self._document_vectors,
                    expected_rows=len(self._chunk_ids),
                )
            )

        self._embedding_dim = self._document_vectors.shape[1]

    @staticmethod
    def _validate_vectors(
        vectors: np.ndarray,
        expected_rows: int,
        expected_dim: int | None = None,
    ) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Encoder output must be a 2D array")

        if vectors.shape[0] != expected_rows:
            raise ValueError("Encoder output row count does not match input text count")

        if vectors.shape[1] == 0:
            raise ValueError("Embedding dimension must be greater than zero")

        if expected_dim is not None and vectors.shape[1] != expected_dim:
            raise ValueError("Embedding dimension does not match document vectors")

        if not np.isfinite(vectors).all():
            raise ValueError("Encoder output must contain only finite values")

        return vectors

    @staticmethod
    def _normalize(vectors: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)

        if np.any(norms <= 1e-12):
            raise ValueError("Embedding vectors must have non-zero magnitude")

        return vectors / norms

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        query = validate_query(query)
        k = validate_k(k)

        start = perf_counter()

        query_text = f"{self.query_prefix}{query}"
        query_vectors = self._validate_vectors(
            self.encoder.encode([query_text]),
            expected_rows=1,
            expected_dim=self._embedding_dim,
        )
        query_vector = self._normalize(query_vectors)[0]

        scores = self._document_vectors @ query_vector

        ranked_indices = sorted(
            range(len(scores)),
            key=lambda index: (-float(scores[index]), index),
        )[:k]

        hits = [
            RetrievalHit(
                chunk_id=self._chunk_ids[index],
                doc_id=self.store.chunks[index].doc_id,
                score=float(scores[index]),
                rank=rank,
                stage=self.name,
            )
            for rank, index in enumerate(ranked_indices, start=1)
        ]

        elapsed_ms = (perf_counter() - start) * 1000

        return RetrievalResult(
            hits=hits,
            trace=[
                TraceEvent(
                    stage=self.name,
                    status="ok",
                    latency_ms=elapsed_ms,
                    detail={
                        "returned_hits": len(hits),
                        "embedding_dim": self._embedding_dim,
                        "cache_hit": self.cache_hit,
                    },
                )
            ],
        )
