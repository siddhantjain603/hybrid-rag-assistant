from dataclasses import replace

import pytest

from backend.app.core.corpus import CorpusDocument
from backend.app.core.parent_child import build_parent_child_chunks
from backend.app.core.store import ChunkConfig, ChunkStore, build_store


def create_test_store() -> ChunkStore:
    document = CorpusDocument(
        doc_id="test-doc",
        source="retrieval.md",
        text="# Retrieval\n\n" + " ".join(f"token{i}" for i in range(1500)),
    )

    parents, children = build_parent_child_chunks(
        document,
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    return ChunkStore(chunks=children, parents=parents)


def test_store_preserves_chunk_order():
    store = create_test_store()

    positions = [chunk.char_start for chunk in store.chunks]

    assert positions == sorted(positions)
    assert len(store) == len(store.chunks)


def test_store_get_returns_correct_chunk():
    store = create_test_store()
    expected = store.chunks[0]

    assert store.get(expected.chunk_id) == expected
    assert store.get("unknown-chunk") is None


def test_store_parent_lookup():
    store = create_test_store()
    child = store.chunks[0]

    parent = store.parent_of(child.chunk_id)

    assert parent is not None
    assert parent.parent_id == child.parent_id


def test_store_parent_lookup_for_unknown_chunk():
    store = create_test_store()

    assert store.parent_of("unknown-chunk") is None


def test_store_texts_use_contextual_text():
    store = create_test_store()

    assert store.texts() == [chunk.contextual_text for chunk in store.chunks]


def test_store_rejects_empty_chunks():
    with pytest.raises(ValueError, match="at least one child chunk"):
        ChunkStore(chunks=[])


def test_store_rejects_duplicate_chunk_ids():
    store = create_test_store()
    duplicate_chunks = [store.chunks[0], store.chunks[0]]

    with pytest.raises(ValueError, match="must be unique"):
        ChunkStore(chunks=duplicate_chunks)


def test_content_hash_is_stable():
    first = create_test_store()
    second = create_test_store()

    assert first.content_hash == second.content_hash


def test_content_hash_changes_when_chunk_content_changes():
    store = create_test_store()
    original_hash = store.content_hash

    first_chunk = store.chunks[0]
    modified_chunk = replace(
        first_chunk,
        text=first_chunk.text + " changed",
    )

    modified_chunks = [modified_chunk, *store.chunks[1:]]
    modified_store = ChunkStore(chunks=modified_chunks)

    assert modified_store.content_hash != original_hash


def test_build_store_loads_markdown_documents(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "retrieval.md").write_text(
        "# Retrieval\n\n" + " ".join(f"token{i}" for i in range(300)),
        encoding="utf-8",
    )

    store = build_store(docs_dir)

    assert len(store) > 0
    assert store.corpus_hash
    assert store.describe()["chunks"] == len(store)


def test_build_store_records_document_metadata(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "retrieval.md").write_text(
        "# Retrieval\n\n" + " ".join(f"token{i}" for i in range(300)),
        encoding="utf-8",
    )

    store = build_store(docs_dir)

    assert len(store.metadata) == 1
    assert list(store.metadata.values()) == [{"source": "retrieval.md"}]


def test_build_store_uses_custom_chunk_config(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "retrieval.md").write_text(
        "# Retrieval\n\n" + " ".join(f"token{i}" for i in range(500)),
        encoding="utf-8",
    )

    config = ChunkConfig(
        parent_max_tokens=120,
        child_max_tokens=40,
        overlap_tokens=10,
    )

    store = build_store(docs_dir, config=config)

    assert store.config == config
    assert len(store) > 1


def test_build_store_rejects_empty_corpus(tmp_path):
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir()

    (docs_dir / "empty.md").write_text("", encoding="utf-8")

    with pytest.raises(ValueError, match="No non-empty Markdown documents"):
        build_store(docs_dir)
