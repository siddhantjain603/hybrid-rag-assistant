import pytest

from backend.app.core.corpus import (
    CorpusDocument,
    compute_corpus_hash,
    load_corpus,
)


def test_load_corpus_reads_markdown_files(tmp_path):
    (tmp_path / "first.md").write_text("# First document", encoding="utf-8")
    (tmp_path / "second.md").write_text("# Second document", encoding="utf-8")

    documents = load_corpus(tmp_path)

    assert len(documents) == 2
    assert documents[0].source == "first.md"
    assert documents[1].source == "second.md"


def test_load_corpus_supports_nested_directories(tmp_path):
    nested_dir = tmp_path / "technical"
    nested_dir.mkdir()
    (nested_dir / "rag.md").write_text("# RAG", encoding="utf-8")

    documents = load_corpus(tmp_path)

    assert len(documents) == 1
    assert documents[0].source == "technical/rag.md"


def test_load_corpus_skips_empty_files(tmp_path):
    (tmp_path / "empty.md").write_text("   \n  ", encoding="utf-8")
    (tmp_path / "valid.md").write_text("# Valid document", encoding="utf-8")

    documents = load_corpus(tmp_path)

    assert len(documents) == 1
    assert documents[0].source == "valid.md"


def test_load_corpus_generates_stable_document_ids(tmp_path):
    file_path = tmp_path / "rag.md"
    file_path.write_text("# RAG", encoding="utf-8")

    first_load = load_corpus(tmp_path)
    second_load = load_corpus(tmp_path)

    assert first_load[0].doc_id == second_load[0].doc_id


def test_load_corpus_raises_error_for_missing_directory(tmp_path):
    missing_dir = tmp_path / "missing"

    with pytest.raises(FileNotFoundError):
        load_corpus(missing_dir)


def test_corpus_hash_is_deterministic():
    documents = [
        CorpusDocument(doc_id="1", source="a.md", text="Document A"),
        CorpusDocument(doc_id="2", source="b.md", text="Document B"),
    ]

    first_hash = compute_corpus_hash(documents)
    second_hash = compute_corpus_hash(documents[::-1])

    assert first_hash == second_hash


def test_corpus_hash_changes_when_document_content_changes():
    original = [
        CorpusDocument(doc_id="1", source="a.md", text="Original content"),
    ]
    modified = [
        CorpusDocument(doc_id="1", source="a.md", text="Updated content"),
    ]

    assert compute_corpus_hash(original) != compute_corpus_hash(modified)


def test_corpus_hash_changes_when_document_is_added():
    original = [
        CorpusDocument(doc_id="1", source="a.md", text="Document A"),
    ]
    updated = original + [
        CorpusDocument(doc_id="2", source="b.md", text="Document B"),
    ]

    assert compute_corpus_hash(original) != compute_corpus_hash(updated)
