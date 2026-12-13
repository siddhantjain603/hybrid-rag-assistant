"""Semantic cache from P1 (semantic-cache-assistant, core/cache.py).

Same lookup logic and 0.25 cosine-distance threshold. Changes for P2: the encoder
is injected so the app loads MiniLM once, and the cached value can be any object.
"""

from typing import Any

import numpy as np

from backend.app.core.dense import Encoder

DEFAULT_THRESHOLD = 0.25


class SemanticCache:
    def __init__(self, encoder: Encoder, threshold: float = DEFAULT_THRESHOLD) -> None:
        self.encoder = encoder
        self.threshold = threshold
        self._vectors: list[np.ndarray] = []
        self._values: list[Any] = []

    def __len__(self) -> int:
        return len(self._values)

    def _embed(self, question: str) -> np.ndarray:
        vector = np.asarray(self.encoder.encode([question])[0], dtype=np.float32)
        return vector / (np.linalg.norm(vector) or 1.0)

    def lookup(self, question: str) -> tuple[Any, float | None]:
        """Return (value, distance). The value is None on a miss."""
        if not self._values:
            return None, None

        query = self._embed(question)
        distances = [float(1.0 - np.dot(query, vector)) for vector in self._vectors]
        best = int(np.argmin(distances))

        if distances[best] <= self.threshold:
            return self._values[best], distances[best]

        return None, distances[best]

    def store(self, question: str, value: Any) -> None:
        self._vectors.append(self._embed(question))
        self._values.append(value)
