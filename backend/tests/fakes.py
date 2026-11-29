from hashlib import sha256

import numpy as np

from backend.app.core.bm25 import tokenize
from backend.app.core.interfaces import RetrievalHit, RetrievalResult, TraceEvent
from backend.app.core.parent_child import ChildChunk
from backend.app.core.store import ChunkStore

SAMPLE = [
    (
        "Fusion",
        "Reciprocal Rank Fusion merges ranked lists by rank position using the constant k=60.",
    ),
    ("BM25", "BM25 scores documents using term frequency and inverse document frequency."),
    ("Dense", "Dense retrieval embeds text into vectors and compares them with cosine similarity."),
    ("Config", "The CACHE_DISTANCE_THRESHOLD setting controls when a cached answer is reused."),
    ("Rerank", "Cross-encoder rerankers read the query and the passage together."),
    ("HyDE", "HyDE writes a hypothetical answer passage before searching."),
    ("Demo", "Streamlit renders the interactive demo page."),
    ("LLM", "Groq serves the language model used for answer generation."),
]


def make_chunk(index: int, heading: str, text: str) -> ChildChunk:
    return ChildChunk(
        doc_id=f"doc{index}",
        chunk_id=f"doc{index}_parent_0_child_0",
        parent_id=f"doc{index}_parent_0",
        source=f"{index:02d}-sample.md",
        heading_path=("Sample", heading),
        text=text,
        token_count=len(text.split()),
        char_start=0,
        char_end=len(text),
    )


def make_store(samples: list[tuple[str, str]] | None = None) -> ChunkStore:
    samples = samples or SAMPLE
    chunks = [make_chunk(index, heading, text) for index, (heading, text) in enumerate(samples)]
    return ChunkStore(chunks, corpus_hash="test")


class FakeEncoder:
    """Deterministic bag-of-words vectors, so tests never download a model."""

    def __init__(self, dim: int = 256) -> None:
        self.dim = dim
        self.calls: list[list[str]] = []

    def encode(self, texts: list[str]) -> np.ndarray:
        self.calls.append(list(texts))
        vectors = np.zeros((len(texts), self.dim), dtype=np.float32)

        for row, text in enumerate(texts):
            for token in tokenize(text):
                column = int(sha256(token.encode("utf-8")).hexdigest(), 16) % self.dim
                vectors[row, column] += 1.0

        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        return vectors / np.maximum(norms, 1e-12)


class FakeRetriever:
    """A canned retriever for testing pipeline composition."""

    name = "fake"

    def __init__(self, chunk_ids: list[str]) -> None:
        self._chunk_ids = chunk_ids

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        hits = [
            RetrievalHit(
                chunk_id=chunk_id,
                doc_id="d",
                score=1.0 / rank,
                rank=rank,
                stage=self.name,
            )
            for rank, chunk_id in enumerate(self._chunk_ids[:k], start=1)
        ]

        return RetrievalResult(
            hits=hits,
            trace=[TraceEvent("fake", "ok", 0.0)],
        )
