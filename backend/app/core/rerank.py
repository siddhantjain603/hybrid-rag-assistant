"""Cross-encoder reranking of retrieved chunks."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

from backend.app.core.interfaces import RetrievalHit, validate_k, validate_query
from backend.app.core.store import ChunkStore

TINYBERT = "ms-marco-TinyBERT-L-2-v2"
MINILM_L12 = "ms-marco-MiniLM-L-12-v2"


class Reranker(Protocol):
    """Scores each passage against the query. Higher means more relevant."""

    def score(self, query: str, passages: list[str]) -> list[float]: ...


class FlashRankReranker:
    """Lazy adapter around a FlashRank cross-encoder."""

    def __init__(self, model_name: str = TINYBERT, cache_dir: str | Path = ".cache/flashrank"):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir)
        self._ranker = None

    def score(self, query: str, passages: list[str]) -> list[float]:
        from flashrank import Ranker, RerankRequest

        if self._ranker is None:
            self.cache_dir.mkdir(parents=True, exist_ok=True)
            self._ranker = Ranker(model_name=self.model_name, cache_dir=str(self.cache_dir))

        request = RerankRequest(
            query=query,
            passages=[{"id": index, "text": text} for index, text in enumerate(passages)],
        )
        scores = {item["id"]: float(item["score"]) for item in self._ranker.rerank(request)}

        return [scores[index] for index in range(len(passages))]


def rerank_hits(
    query: str,
    hits: Sequence[RetrievalHit],
    store: ChunkStore,
    reranker: Reranker,
    top_n: int = 5,
) -> list[RetrievalHit]:
    """Reorder hits by cross-encoder score, keeping input order on ties."""
    query = validate_query(query)
    top_n = validate_k(top_n)

    if not hits:
        return []

    passages = []

    for hit in hits:
        chunk = store.get(hit.chunk_id)

        if chunk is None:
            raise ValueError(f"Unknown chunk ID: {hit.chunk_id}")

        passages.append(chunk.contextual_text)

    scores = reranker.score(query, passages)

    if len(scores) != len(hits):
        raise ValueError("Reranker must return one score per passage")

    order = sorted(range(len(hits)), key=lambda index: (-scores[index], index))[:top_n]

    return [
        RetrievalHit(
            chunk_id=hits[index].chunk_id,
            doc_id=hits[index].doc_id,
            score=scores[index],
            rank=rank,
            stage="rerank",
        )
        for rank, index in enumerate(order, start=1)
    ]
