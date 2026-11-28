from dataclasses import dataclass

from backend.app.core.chunking import (
    _extract_sections,
    _split_section,
)
from backend.app.core.corpus import CorpusDocument

PARENT_MAX_TOKENS = 600
CHILD_MAX_TOKENS = 200
OVERLAP_TOKENS = 40


@dataclass(frozen=True)
class ParentChunk:
    doc_id: str
    parent_id: str
    source: str
    heading_path: tuple[str, ...]
    text: str
    token_count: int


@dataclass(frozen=True)
class ChildChunk:
    doc_id: str
    chunk_id: str
    parent_id: str
    source: str
    heading_path: tuple[str, ...]
    text: str
    token_count: int


def build_parent_child_chunks(
    document: CorpusDocument,
    parent_max_tokens: int = PARENT_MAX_TOKENS,
    child_max_tokens: int = CHILD_MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Create parent chunks and their child chunks from a document."""
    if parent_max_tokens <= 0:
        raise ValueError("parent_max_tokens must be greater than zero")

    if child_max_tokens <= 0:
        raise ValueError("child_max_tokens must be greater than zero")

    if child_max_tokens > parent_max_tokens:
        raise ValueError("child_max_tokens cannot exceed parent_max_tokens")

    if overlap_tokens < 0 or overlap_tokens >= child_max_tokens:
        raise ValueError("overlap_tokens must be between zero and child_max_tokens - 1")

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    parent_index = 0

    for heading_path, section_text in _extract_sections(document.text):
        parent_segments = _split_section(
            section_text,
            max_tokens=parent_max_tokens,
            overlap_tokens=overlap_tokens,
        )

        for parent_text, parent_token_count in parent_segments:
            parent_id = f"{document.doc_id}_parent_{parent_index}"

            parent = ParentChunk(
                doc_id=document.doc_id,
                parent_id=parent_id,
                source=document.source,
                heading_path=heading_path,
                text=parent_text,
                token_count=parent_token_count,
            )

            parents.append(parent)

            child_segments = _split_section(
                parent.text,
                max_tokens=child_max_tokens,
                overlap_tokens=overlap_tokens,
            )

            for child_index, (child_text, child_token_count) in enumerate(child_segments):
                children.append(
                    ChildChunk(
                        doc_id=document.doc_id,
                        chunk_id=f"{parent_id}_child_{child_index}",
                        parent_id=parent_id,
                        source=document.source,
                        heading_path=heading_path,
                        text=child_text,
                        token_count=child_token_count,
                    )
                )

            parent_index += 1

    return parents, children
