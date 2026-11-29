import json
from hashlib import sha256
from pathlib import Path
from zipfile import BadZipFile

import numpy as np


class EmbeddingCache:
    """Persistent cache for document embedding vectors."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def make_key(
        content_hash: str,
        model_name: str,
        document_prefix: str,
    ) -> str:
        """Create a deterministic key for a specific embedding configuration."""
        payload = {
            "content_hash": content_hash,
            "model_name": model_name,
            "document_prefix": document_prefix,
        }
        serialized = json.dumps(
            payload,
            sort_keys=True,
            ensure_ascii=False,
        )
        return sha256(serialized.encode("utf-8")).hexdigest()

    def _cache_path(self, cache_key: str) -> Path:
        return self.cache_dir / f"{cache_key}.npz"

    def load(
        self,
        cache_key: str,
        chunk_ids: list[str],
        expected_dim: int | None = None,
    ) -> np.ndarray | None:
        """Load vectors if the cache exists and passes validation."""
        path = self._cache_path(cache_key)

        if not path.is_file():
            return None

        try:
            with np.load(path, allow_pickle=False) as cached:
                vectors = cached["vectors"]
                cached_chunk_ids = cached["chunk_ids"].tolist()
                metadata = json.loads(str(cached["metadata"].item()))

            if metadata.get("cache_key") != cache_key:
                return None

            if cached_chunk_ids != chunk_ids:
                return None

            if vectors.ndim != 2:
                return None

            if vectors.shape[0] != len(chunk_ids):
                return None

            if expected_dim is not None and vectors.shape[1] != expected_dim:
                return None

            if vectors.shape[1] == 0 or not np.isfinite(vectors).all():
                return None

            return np.asarray(vectors, dtype=np.float32)

        except (
            OSError,
            ValueError,
            KeyError,
            TypeError,
            EOFError,
            BadZipFile,
        ):
            return None

    def save(
        self,
        cache_key: str,
        chunk_ids: list[str],
        vectors: np.ndarray,
    ) -> None:
        """Validate and atomically persist embedding vectors."""
        vectors = np.asarray(vectors, dtype=np.float32)

        if vectors.ndim != 2:
            raise ValueError("Embedding vectors must be a 2D array")

        if vectors.shape[0] != len(chunk_ids):
            raise ValueError("Vector count must match the number of chunk IDs")

        if vectors.shape[1] == 0:
            raise ValueError("Embedding dimension must be greater than zero")

        if not np.isfinite(vectors).all():
            raise ValueError("Embedding vectors must contain only finite values")

        metadata = json.dumps({"cache_key": cache_key})

        path = self._cache_path(cache_key)
        temporary_path = path.with_suffix(".tmp")

        try:
            with temporary_path.open("wb") as file:
                np.savez_compressed(
                    file,
                    vectors=vectors,
                    chunk_ids=np.asarray(chunk_ids, dtype=str),
                    metadata=np.asarray(metadata),
                )

            temporary_path.replace(path)

        finally:
            if temporary_path.exists():
                temporary_path.unlink()
