from dataclasses import asdict, dataclass
from functools import cached_property
from hashlib import sha256
from pathlib import Path

from backend.app.core.chunking import MIN_TOKENS
from backend.app.core.corpus import compute_corpus_hash, load_corpus
from backend.app.core.parent_child import (
    CHILD_MAX_TOKENS,
    OVERLAP_TOKENS,
    PARENT_MAX_TOKENS,
    ChildChunk,
    ParentChunk,
    build_parent_child_chunks,
)


@dataclass(frozen=True)
class ChunkConfig:
    parent_max_tokens: int = PARENT_MAX_TOKENS
    child_max_tokens: int = CHILD_MAX_TOKENS
    overlap_tokens: int = OVERLAP_TOKENS
    min_tokens: int = MIN_TOKENS


class ChunkStore:
    def __init__(
        self,
        chunks: list[ChildChunk],
        parents: list[ParentChunk] | None = None,
        corpus_hash: str = "",
        config: ChunkConfig | None = None,
        metadata: dict | None = None,
    ) -> None:
        if not chunks:
            raise ValueError("ChunkStore requires at least one child chunk")

        chunk_ids = [chunk.chunk_id for chunk in chunks]

        if len(chunk_ids) != len(set(chunk_ids)):
            raise ValueError("Child chunk IDs must be unique")

        self._chunks = tuple(chunks)
        self._chunk_positions = {chunk.chunk_id: index for index, chunk in enumerate(self._chunks)}
        self._parents = {parent.parent_id: parent for parent in (parents or [])}
        self.corpus_hash = corpus_hash
        self.config = config or ChunkConfig()
        self.metadata = metadata or {}

    @property
    def chunks(self) -> tuple[ChildChunk, ...]:
        return self._chunks

    def __len__(self) -> int:
        return len(self._chunks)

    def get(self, chunk_id: str) -> ChildChunk | None:
        position = self._chunk_positions.get(chunk_id)

        if position is None:
            return None

        return self._chunks[position]

    def parent_of(self, chunk_id: str) -> ParentChunk | None:
        chunk = self.get(chunk_id)

        if chunk is None:
            return None

        return self._parents.get(chunk.parent_id)

    def texts(self) -> list[str]:
        return [chunk.contextual_text for chunk in self._chunks]

    @cached_property
    def content_hash(self) -> str:
        hasher = sha256()

        for chunk in self._chunks:
            hasher.update(chunk.chunk_id.encode("utf-8"))
            hasher.update(b"\0")
            hasher.update(chunk.contextual_text.encode("utf-8"))
            hasher.update(b"\0")

        return hasher.hexdigest()

    def describe(self) -> dict:
        return {
            "chunks": len(self._chunks),
            "parents": len(self._parents),
            "corpus_hash": self.corpus_hash[:12],
            "content_hash": self.content_hash[:12],
            "config": asdict(self.config),
        }


def build_store(
    docs_dir: str | Path,
    config: ChunkConfig | None = None,
) -> ChunkStore:
    config = config or ChunkConfig()
    documents = load_corpus(docs_dir)

    if not documents:
        raise ValueError(f"No non-empty Markdown documents found in: {docs_dir}")

    all_parents: list[ParentChunk] = []
    all_children: list[ChildChunk] = []
    metadata: dict[str, dict[str, str]] = {}

    for document in documents:
        parents, children = build_parent_child_chunks(
            document,
            parent_max_tokens=config.parent_max_tokens,
            child_max_tokens=config.child_max_tokens,
            overlap_tokens=config.overlap_tokens,
            min_tokens=config.min_tokens,
        )

        all_parents.extend(parents)
        all_children.extend(children)
        metadata[document.doc_id] = {"source": document.source}

    return ChunkStore(
        chunks=all_children,
        parents=all_parents,
        corpus_hash=compute_corpus_hash(documents),
        config=config,
        metadata=metadata,
    )
