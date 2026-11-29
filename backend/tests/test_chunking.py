import pytest

from backend.app.core.chunking import (
    MAX_TOKENS,
    OVERLAP_TOKENS,
    chunk_corpus,
    chunk_document,
    get_tokenizer,
)
from backend.app.core.corpus import CorpusDocument


@pytest.fixture(scope="session")
def tokenizer():
    return get_tokenizer()


def make_document(text: str) -> CorpusDocument:
    return CorpusDocument(
        doc_id="test-doc",
        source="test.md",
        text=text,
    )


def test_chunks_respect_maximum_token_limit(tokenizer):
    document = make_document(" ".join(["retrieval"] * 450))

    chunks = chunk_document(document)

    assert len(chunks) > 1
    assert all(chunk.token_count <= MAX_TOKENS for chunk in chunks)
    assert all(
        len(tokenizer.encode(chunk.text, add_special_tokens=False)) <= MAX_TOKENS
        for chunk in chunks
    )


def test_chunks_have_exact_token_overlap(tokenizer):
    document = make_document(" ".join(["retrieval"] * 450))

    chunks = chunk_document(document)

    assert len(chunks) >= 2

    for previous, current in zip(chunks, chunks[1:]):
        previous_tokens = tokenizer.encode(
            previous.text,
            add_special_tokens=False,
        )
        current_tokens = tokenizer.encode(
            current.text,
            add_special_tokens=False,
        )

        assert previous_tokens[-OVERLAP_TOKENS:] == current_tokens[:OVERLAP_TOKENS]


def test_heading_hierarchy_is_preserved():
    document = make_document(
        "# Retrieval\n"
        "Retrieval overview.\n"
        "## Dense Search\n"
        "Dense search details.\n"
        "## Sparse Search\n"
        "Sparse search details.\n"
        "# Generation\n"
        "Generation details."
    )

    chunks = chunk_document(document, min_tokens=1)

    heading_paths = [chunk.heading_path for chunk in chunks]

    assert heading_paths == [
        ("Retrieval",),
        ("Retrieval", "Dense Search"),
        ("Retrieval", "Sparse Search"),
        ("Generation",),
    ]


def test_chunks_do_not_cross_section_boundaries():
    document = make_document(
        "# First Section\n"
        + " ".join(["alpha"] * 250)
        + "\n# Second Section\n"
        + " ".join(["beta"] * 250)
    )

    chunks = chunk_document(document)

    first_section_chunks = [chunk for chunk in chunks if chunk.heading_path == ("First Section",)]
    second_section_chunks = [chunk for chunk in chunks if chunk.heading_path == ("Second Section",)]

    assert first_section_chunks
    assert second_section_chunks

    assert all("beta" not in chunk.text for chunk in first_section_chunks)
    assert all("alpha" not in chunk.text for chunk in second_section_chunks)


def test_empty_document_produces_no_chunks():
    document = make_document("   \n   ")

    assert chunk_document(document) == []


def test_invalid_chunk_size_raises_error():
    document = make_document("Some content.")

    try:
        chunk_document(document, max_tokens=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid max_tokens")


def test_invalid_overlap_raises_error():
    document = make_document("Some content.")

    try:
        chunk_document(document, max_tokens=100, overlap_tokens=100)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for invalid overlap_tokens")


def test_chunk_ids_are_unique():
    document = make_document(" ".join(["retrieval"] * 450))

    chunks = chunk_document(document)
    chunk_ids = [chunk.chunk_id for chunk in chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_chunk_metadata_is_preserved():
    document = make_document("# RAG\nRetrieval augmented generation.")

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].doc_id == document.doc_id
    assert chunks[0].source == document.source
    assert chunks[0].heading_path == ("RAG",)


def test_chunk_corpus_processes_multiple_documents():
    documents = [
        make_document("# First\nFirst document content."),
        CorpusDocument(
            doc_id="second-doc",
            source="second.md",
            text="# Second\nSecond document content.",
        ),
    ]

    chunks = chunk_corpus(documents)

    assert len(chunks) == 2
    assert {chunk.doc_id for chunk in chunks} == {"test-doc", "second-doc"}


def test_contextual_text_includes_heading_hierarchy():
    document = make_document(
        "# Retrieval\nRetrieval overview.\n## Dense Search\nDense search details."
    )

    chunks = chunk_document(document, min_tokens=1)

    dense_chunk = next(
        chunk for chunk in chunks if chunk.heading_path == ("Retrieval", "Dense Search")
    )

    assert dense_chunk.contextual_text == ("Retrieval > Dense Search\nDense search details.")


def test_contextual_text_without_headings_returns_original_text():
    document = make_document("Retrieval augmented generation.")

    chunks = chunk_document(document)

    assert len(chunks) == 1
    assert chunks[0].contextual_text == chunks[0].text


def test_chunk_character_offsets_match_original_document():
    document = make_document(
        "# Retrieval\n\n"
        "This is the first section with enough content to test offsets.\n"
        "## Dense Search\n\n" + " ".join(["embedding"] * 250)
    )

    chunks = chunk_document(document)

    assert chunks

    for chunk in chunks:
        extracted_text = document.text[chunk.char_start : chunk.char_end]

        assert extracted_text == chunk.text
        assert 0 <= chunk.char_start < chunk.char_end <= len(document.text)


def test_merge_short_sections_preserves_headings_and_offsets():
    from backend.app.core.chunking import (
        _extract_sections,
        _merge_short_sections,
    )

    text = (
        "# Retrieval\n\n"
        "## Overview\n"
        "Retrieval overview content.\n\n"
        "## Dense Search\n"
        "Dense search content.\n\n"
        "# Generation\n\n"
        "## Prompting\n"
        "Prompting content."
    )

    sections = _extract_sections(text)

    merged = _merge_short_sections(
        text,
        sections,
        min_tokens=10000,
    )

    assert len(merged) == 2

    first_heading_path, first_text, first_start = merged[0]

    assert first_heading_path == ("Retrieval", "Overview")
    assert "## Dense Search" in first_text
    assert text[first_start : first_start + len(first_text)] == first_text

    second_heading_path, second_text, second_start = merged[1]

    assert second_heading_path == ("Generation", "Prompting")
    assert text[second_start : second_start + len(second_text)] == second_text


def test_merge_short_sections_rejects_invalid_min_tokens():
    from backend.app.core.chunking import _merge_short_sections

    try:
        _merge_short_sections("", [], min_tokens=0)
    except ValueError:
        pass
    else:
        raise AssertionError("Expected ValueError for min_tokens=0")


def test_chunk_document_merges_short_sections_by_default():
    document = make_document(
        "# Retrieval\n"
        + " ".join(["retrieval"] * 70)
        + "\n## Dense Search\n"
        + "Short dense search content."
    )

    chunks = chunk_document(document)

    assert len(chunks) == 1

    chunk = chunks[0]

    assert chunk.heading_path == ("Retrieval",)
    assert "## Dense Search" in chunk.text
    assert "Short dense search content." in chunk.text
    assert document.text[chunk.char_start : chunk.char_end] == chunk.text
    assert chunk.token_count <= 200


def test_chunk_corpus_passes_min_tokens(monkeypatch):
    document = CorpusDocument(
        doc_id="test-doc",
        source="test.md",
        text="# Retrieval\n\nTest content for chunking.",
    )

    captured = {}

    def fake_chunk_document(document, **kwargs):
        captured.update(kwargs)
        return []

    monkeypatch.setattr(
        "backend.app.core.chunking.chunk_document",
        fake_chunk_document,
    )

    chunk_corpus([document], min_tokens=30)

    assert captured["min_tokens"] == 30
