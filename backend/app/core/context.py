"""Turn ranked child hits into the passages handed to a generator."""

from collections.abc import Sequence
from dataclasses import dataclass

from backend.app.core.interfaces import RetrievalHit, validate_k
from backend.app.core.store import ChunkStore


@dataclass(frozen=True)
class ContextPassage:
    passage_id: str
    doc_id: str
    source: str
    text: str
    token_count: int
    chunk_ids: tuple[str, ...]


def build_context(
    hits: Sequence[RetrievalHit],
    store: ChunkStore,
    use_parents: bool = False,
    token_budget: int = 2000,
) -> list[ContextPassage]:
    """Build passages in rank order within a token budget.

    With use_parents, each child is replaced by its parent and a parent appears once.
    A passage that does not fit is skipped, so a smaller lower-ranked one may still fit.
    Budgeting counts chunk body tokens, not the added heading line.
    """
    token_budget = validate_k(token_budget)
    units: dict[str, object] = {}
    matched: dict[str, list[str]] = {}

    for hit in hits:
        chunk = store.get(hit.chunk_id)

        if chunk is None:
            raise ValueError(f"Unknown chunk ID: {hit.chunk_id}")

        unit = chunk
        key = chunk.chunk_id

        if use_parents:
            unit = store.parent_of(chunk.chunk_id)

            if unit is None:
                raise ValueError(f"Missing parent for chunk: {chunk.chunk_id}")

            key = unit.parent_id

        units.setdefault(key, unit)
        matched.setdefault(key, []).append(chunk.chunk_id)

    passages: list[ContextPassage] = []
    used = 0

    for key, unit in units.items():
        if used + unit.token_count > token_budget:
            continue

        used += unit.token_count
        passages.append(
            ContextPassage(
                passage_id=key,
                doc_id=unit.doc_id,
                source=unit.source,
                text=unit.contextual_text,
                token_count=unit.token_count,
                chunk_ids=tuple(matched[key]),
            )
        )

    return passages
