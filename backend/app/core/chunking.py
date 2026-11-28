from dataclasses import dataclass

from transformers import AutoTokenizer

from backend.app.core.corpus import CorpusDocument

TOKENIZER_NAME = "sentence-transformers/all-MiniLM-L6-v2"
MAX_TOKENS = 200
OVERLAP_TOKENS = 40

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_NAME)


@dataclass(frozen=True)
class DocumentChunk:
    doc_id: str
    chunk_id: str
    source: str
    heading_path: tuple[str, ...]
    text: str
    token_count: int


def _extract_sections(text: str) -> list[tuple[tuple[str, ...], str]]:
    """Split Markdown text into sections while preserving heading hierarchy."""
    sections = []
    heading_stack: list[str] = []
    current_lines: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()

        if stripped.startswith("#"):
            heading_level = len(stripped) - len(stripped.lstrip("#"))

            if heading_level <= 6 and stripped[heading_level : heading_level + 1] == " ":
                if current_lines:
                    section_text = "\n".join(current_lines).strip()
                    if section_text:
                        sections.append((tuple(heading_stack), section_text))
                    current_lines = []

                heading = stripped[heading_level:].strip()
                heading_stack = heading_stack[: heading_level - 1]
                heading_stack.append(heading)

                continue

        current_lines.append(line)

    if current_lines:
        section_text = "\n".join(current_lines).strip()
        if section_text:
            sections.append((tuple(heading_stack), section_text))

    return sections


def _split_section(
    text: str,
    max_tokens: int,
    overlap_tokens: int,
) -> list[tuple[str, int]]:
    """Split a section into token-limited chunks while preserving source text."""
    encoded = tokenizer(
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

        char_start = offsets[start][0]
        char_end = offsets[end - 1][1]

        chunk_text = text[char_start:char_end].strip()

        if chunk_text:
            chunks.append((chunk_text, end - start))

        if end == len(token_ids):
            break

        start = end - overlap_tokens

    return chunks


def chunk_document(
    document: CorpusDocument,
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """Create heading-aware chunks from a corpus document."""
    if max_tokens <= 0:
        raise ValueError("max_tokens must be greater than zero")

    if overlap_tokens < 0 or overlap_tokens >= max_tokens:
        raise ValueError("overlap_tokens must be between zero and max_tokens - 1")

    chunks = []
    chunk_index = 0

    sections = _extract_sections(document.text)

    for heading_path, section_text in sections:
        section_chunks = _split_section(
            section_text,
            max_tokens=max_tokens,
            overlap_tokens=overlap_tokens,
        )

        for chunk_text, token_count in section_chunks:
            chunks.append(
                DocumentChunk(
                    doc_id=document.doc_id,
                    chunk_id=f"{document.doc_id}_{chunk_index}",
                    source=document.source,
                    heading_path=heading_path,
                    text=chunk_text,
                    token_count=token_count,
                )
            )
            chunk_index += 1

    return chunks


def chunk_corpus(
    documents: list[CorpusDocument],
    max_tokens: int = MAX_TOKENS,
    overlap_tokens: int = OVERLAP_TOKENS,
) -> list[DocumentChunk]:
    """Chunk all documents in a corpus."""
    chunks = []

    for document in documents:
        chunks.extend(
            chunk_document(
                document,
                max_tokens=max_tokens,
                overlap_tokens=overlap_tokens,
            )
        )

    return chunks
