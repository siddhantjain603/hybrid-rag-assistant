from dataclasses import dataclass
from functools import lru_cache

from transformers import AutoTokenizer

from backend.app.core.corpus import CorpusDocument

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 200
OVERLAP_TOKENS = 40
MIN_TOKENS = 60


@lru_cache(maxsize=1)
def get_tokenizer():
    """Load and cache the tokenizer on first use."""
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)
    tokenizer.model_max_length = 1_000_000
    return tokenizer


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_id: str
    source: str
    heading_path: tuple[str, ...]
    text: str
    token_count: int
    char_start: int
    char_end: int

    @property
    def contextual_text(self) -> str:
        """Return chunk text enriched with its Markdown heading context."""
        heading_context = " > ".join(self.heading_path)

        if not heading_context:
            return self.text

        return f"{heading_context}\n{self.text}"


def _extract_sections(
    text: str,
) -> list[tuple[tuple[str, ...], str, int]]:
    """Split Markdown into sections while preserving original character offsets."""
    sections = []
    heading_stack: list[str] = []

    cursor = 0
    section_start = 0

    def append_section(start: int, end: int) -> None:
        raw_text = text[start:end]

        leading_whitespace = len(raw_text) - len(raw_text.lstrip())
        section_text = raw_text.strip()

        if section_text:
            sections.append(
                (
                    tuple(heading_stack),
                    section_text,
                    start + leading_whitespace,
                )
            )

    for line in text.splitlines(keepends=True):
        line_content = line.rstrip("\r\n")
        stripped = line_content.strip()
        line_end = cursor + len(line)

        if stripped.startswith("#"):
            heading_level = len(stripped) - len(stripped.lstrip("#"))

            if heading_level <= 6 and stripped[heading_level : heading_level + 1] == " ":
                append_section(section_start, cursor)

                heading = stripped[heading_level:].strip()
                heading_stack = heading_stack[: heading_level - 1]
                heading_stack.append(heading)

                section_start = line_end

        cursor = line_end

    append_section(section_start, len(text))

    return sections


def _merge_short_sections(
    text: str,
    sections: list[tuple[tuple[str, ...], str, int]],
    min_tokens: int = MIN_TOKENS,
) -> list[tuple[tuple[str, ...], str, int]]:
    """Merge short sections while preserving original text and character offsets."""
    if min_tokens <= 0:
        raise ValueError("min_tokens must be greater than zero")

    if not sections:
        return []

    merged = []

    for heading_path, section_text, section_start in sections:
        token_count = len(
            get_tokenizer()(
                section_text,
                add_special_tokens=False,
            )["input_ids"]
        )

        if (
            token_count < min_tokens
            and merged
            and heading_path
            and merged[-1][0]
            and heading_path[0] == merged[-1][0][0]
        ):
            previous_heading_path, previous_text, previous_start = merged[-1]

            current_end = section_start + len(section_text)
            combined_text = text[previous_start:current_end]

            merged[-1] = (
                previous_heading_path,
                combined_text,
                previous_start,
            )
        else:
            merged.append((heading_path, section_text, section_start))

    return merged


def _split_section_with_offsets(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int, int, int]]:
    """Split a section into token-limited chunks with character offsets."""
    encoded = get_tokenizer()(
        text,
        add_special_tokens=False,
        return_offsets_mapping=True,
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    if not token_ids:
        return []

    chunks = []
    start = 0

    while start < len(token_ids):
        end = min(start + max_tokens, len(token_ids))

        raw_start = offsets[start][0]
        raw_end = offsets[end - 1][1]

        raw_text = text[raw_start:raw_end]

        leading_whitespace = len(raw_text) - len(raw_text.lstrip())
        trailing_whitespace = len(raw_text) - len(raw_text.rstrip())

        chunk_start = raw_start + leading_whitespace
        chunk_end = raw_end - trailing_whitespace

        chunk_text = text[chunk_start:chunk_end]

        if chunk_text:
            chunks.append(
                (
                    chunk_text,
                    end - start,
                    chunk_start,
                    chunk_end,
                )
            )

        if end == len(token_ids):
            break

        start = end - overlap_tokens

    return chunks


def _split_section(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int]]:
    """Split a section into token-limited chunks."""
    return [
        (chunk_text, token_count)
        for chunk_text, token_count, _, _ in _split_section_with_offsets(
            text,
            max_tokens,
            overlap_tokens,
        )
    ]


def chunk_document(
    document: CorpusDocument,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> list[DocumentChunk]:
    """Create heading-aware chunks with original document character offsets."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")

    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be between zero and max_tokens - 1")

    if min_tokens <= 0:
        raise ValueError("min_tokens must be greater than zero")

    if min_tokens > max_tokens:
        raise ValueError("min_tokens cannot exceed max_tokens")

    sections = _extract_sections(document.text)

    sections = _merge_short_sections(
        document.text,
        sections,
        min_tokens=min_tokens,
    )

    chunks = []
    chunk_index = 0

    for heading_path, section_text, section_start in sections:
        section_chunks = _split_section_with_offsets(
            section_text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        for chunk_text, token_count, local_start, local_end in section_chunks:
            chunks.append(
                DocumentChunk(
                    doc_id=document.doc_id,
                    chunk_id=f"{document.doc_id}_{chunk_index}",
                    source=document.source,
                    heading_path=heading_path,
                    text=chunk_text,
                    token_count=token_count,
                    char_start=section_start + local_start,
                    char_end=section_start + local_end,
                )
            )

            chunk_index += 1

    return chunks


def chunk_corpus(
    documents: list[CorpusDocument],
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
    min_tokens: int = MIN_TOKENS,
) -> list[DocumentChunk]:
    """Chunk all documents in a corpus."""
    chunks = []

    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
                min_tokens=min_tokens,
            )
        )

    return chunks
