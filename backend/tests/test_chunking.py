from transformers import AutoTokenizer

from backend.app.core.chunking import (
    MAX_TOKENS,
    OVERLAP_TOKENS,
    chunk_corpus,
    chunk_document,
)
from backend.app.core.corpus import CorpusDocument

tokenizer = AutoTokenizer.from_pretrained("sentence-transformers/all-MiniLM-L6-v2")


def make_document(text: str) -> CorpusDocument:
    return CorpusDocument(
        doc_id="test-doc",
        source="test.md",
        text=text,
    )


def test_chunks_respect_maximum_token_limit():
    document = make_document(" ".join(["retrieval"] * 450))

    chunks = chunk_document(document)

    assert len(chunks) > 1
    assert all(chunk.token_count <= MAX_TOKENS for chunk in chunks)
    assert all(
        len(tokenizer.encode(chunk.text, add_special_tokens=False)) <= MAX_TOKENS
        for chunk in chunks
    )


def test_chunks_have_exact_token_overlap():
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

    chunks = chunk_document(document)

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
