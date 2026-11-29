from dataclasses import dataclass

from backend.app.core.chunking import (
    MIN_TOKENS,
    _extract_sections,
    _merge_short_sections,
    _split_section_with_offsets,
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
    char_start: int
    char_end: int

    @property
    def contextual_text(self) -> str:
        """Return chunk text enriched with its heading hierarchy."""
        heading = " > ".join(self.heading_path)
        return f"{heading}\n{self.text}" if heading else self.text


@dataclass(frozen=True)
class ChildChunk:
    doc_id: str
    chunk_id: str
    parent_id: str
    source: str
    heading_path: tuple[str, ...]
    text: str
    token_count: int
    char_start: int
    char_end: int

    @property
    def contextual_text(self) -> str:
        """Return chunk text enriched with its heading hierarchy."""
        heading = " > ".join(self.heading_path)
        return f"{heading}\n{self.text}" if heading else self.text


def build_parent_child_chunks(
    document: CorpusDocument,
    parent_max_tokens: int = PARENT_MAX_TOKENS,
    child_max_tokens: int = CHILD_MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> tuple[list[ParentChunk], list[ChildChunk]]:
    """Create parent and child chunks with original document character offsets."""

    if parent_max_tokens <= 0:
        raise ValueError("parent_max_tokens must be greater than zero")

    if child_max_tokens <= 0:
        raise ValueError("child_max_tokens must be greater than zero")

    if child_max_tokens > parent_max_tokens:
        raise ValueError("child_max_tokens cannot exceed parent_max_tokens")

    if overlap_tokens < 0 or overlap_tokens >= child_max_tokens:
        raise ValueError("overlap_tokens must be between zero and child_max_tokens - 1")

    if min_tokens <= 0:
        raise ValueError("min_tokens must be greater than zero")

    parents: list[ParentChunk] = []
    children: list[ChildChunk] = []

    parent_index = 0

    # Extract sections and merge short sections before parent splitting.
    sections = _extract_sections(document.text)

    sections = _merge_short_sections(
        document.text,
        sections,
        min_tokens=min_tokens,
    )

    for heading_path, section_text, section_start in sections:
        parent_segments = _split_section_with_offsets(
            section_text,
            max_tokens=parent_max_tokens,
            overlap_tokens=0,
        )

        for (
            parent_text,
            parent_token_count,
            parent_local_start,
            parent_local_end,
        ) in parent_segments:
            parent_id = f"{document.doc_id}_parent_{parent_index}"

            parent_char_start = section_start + parent_local_start
            parent_char_end = section_start + parent_local_end

            parent = ParentChunk(
                doc_id=document.doc_id,
                parent_id=parent_id,
                source=document.source,
                heading_path=heading_path,
                text=parent_text,
                token_count=parent_token_count,
                char_start=parent_char_start,
                char_end=parent_char_end,
            )

            parents.append(parent)

            child_segments = _split_section_with_offsets(
                parent.text,
                max_tokens=child_max_tokens,
                overlap_tokens=overlap_tokens,
            )

            for child_index, (
                child_text,
                child_token_count,
                child_local_start,
                child_local_end,
            ) in enumerate(child_segments):
                children.append(
                    ChildChunk(
                        doc_id=document.doc_id,
                        chunk_id=f"{parent_id}_child_{child_index}",
                        parent_id=parent_id,
                        source=document.source,
                        heading_path=heading_path,
                        text=child_text,
                        token_count=child_token_count,
                        char_start=parent_char_start + child_local_start,
                        char_end=parent_char_start + child_local_end,
                    )
                )

            parent_index += 1

    return parents, children
