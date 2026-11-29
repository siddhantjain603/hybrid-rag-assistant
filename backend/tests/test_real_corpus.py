from pathlib import Path

from backend.app.core.parent_child import CHILD_MAX_TOKENS
from backend.app.core.store import build_store

ROOT_DIR = Path(__file__).resolve().parents[2]
DOCS_DIR = ROOT_DIR / "data" / "docs"


def test_real_corpus_loads_documents():
    store = build_store(DOCS_DIR)

    assert len(store) > 0
    assert len(store.metadata) > 0


def test_real_corpus_child_chunks_respect_token_limit():
    store = build_store(DOCS_DIR)

    assert all(chunk.token_count <= CHILD_MAX_TOKENS for chunk in store.chunks)


def test_real_corpus_chunk_ids_are_unique():
    store = build_store(DOCS_DIR)
    chunk_ids = [chunk.chunk_id for chunk in store.chunks]

    assert len(chunk_ids) == len(set(chunk_ids))


def test_real_corpus_chunks_have_valid_document_metadata():
    store = build_store(DOCS_DIR)

    for chunk in store.chunks:
        assert chunk.doc_id in store.metadata
        assert store.metadata[chunk.doc_id]["source"] == chunk.source


def test_real_corpus_parent_relationships_are_valid():
    store = build_store(DOCS_DIR)

    for chunk in store.chunks:
        parent = store.parent_of(chunk.chunk_id)

        assert parent is not None
        assert parent.parent_id == chunk.parent_id
        assert parent.doc_id == chunk.doc_id


def test_real_corpus_content_hash_is_stable():
    first_store = build_store(DOCS_DIR)
    second_store = build_store(DOCS_DIR)

    assert first_store.content_hash == second_store.content_hash
