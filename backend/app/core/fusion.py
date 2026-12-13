"""Reciprocal Rank Fusion: merge ranked lists by rank position, not raw score."""

from collections.abc import Sequence

from backend.app.core.interfaces import RetrievalHit, validate_k

RRF_K = 60


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[RetrievalHit]],
    k: int = RRF_K,
    top_n: int = 20,
) -> list[RetrievalHit]:
    """Fuse ranked hit lists using RRF(d) = sum of 1 / (k + rank(d)).

    A chunk listed twice in one ranking counts once, at its best rank.
    Ties are broken by best individual rank, then chunk ID.
    """
    k = validate_k(k)
    top_n = validate_k(top_n)

    scores: dict[str, float] = {}
    best_rank: dict[str, int] = {}
    doc_ids: dict[str, str] = {}

    for ranking in rankings:
        seen: set[str] = set()

        for hit in sorted(ranking, key=lambda item: item.rank):
            if hit.chunk_id in seen:
                continue

            seen.add(hit.chunk_id)
            scores[hit.chunk_id] = scores.get(hit.chunk_id, 0.0) + 1.0 / (k + hit.rank)
            best_rank[hit.chunk_id] = min(hit.rank, best_rank.get(hit.chunk_id, hit.rank))
            doc_ids[hit.chunk_id] = hit.doc_id

    ordered = sorted(scores, key=lambda cid: (-scores[cid], best_rank[cid], cid))[:top_n]

    return [
        RetrievalHit(
            chunk_id=chunk_id,
            doc_id=doc_ids[chunk_id],
            score=scores[chunk_id],
            rank=rank,
            stage="rrf",
        )
        for rank, chunk_id in enumerate(ordered, start=1)
    ]
