import subprocess
import sys

import numpy as np
import pytest

from backend.app.core.dense import DenseRetriever
from backend.tests.fakes import FakeEncoder, make_store


def test_dense_retrieves_relevant_chunk(tmp_path):
    store = make_store()
    retriever = DenseRetriever(
        store,
        encoder=FakeEncoder(),
        cache_dir=tmp_path,
    )

    result = retriever.retrieve("BM25 term frequency", k=3)

    assert result.hits
    assert result.hits[0].chunk_id == store.chunks[1].chunk_id
    assert result.hits[0].stage == "dense"
    assert result.hits[0].rank == 1


def test_dense_returns_at_most_k_hits(tmp_path):
    retriever = DenseRetriever(
        make_store(),
        encoder=FakeEncoder(),
        cache_dir=tmp_path,
    )

    result = retriever.retrieve("retrieval", k=2)

    assert len(result.hits) == 2


def test_dense_uses_document_and_query_prefixes(tmp_path):
    encoder = FakeEncoder()
    store = make_store()

    DenseRetriever(
        store,
        encoder=encoder,
        cache_dir=tmp_path,
        document_prefix="document: ",
        query_prefix="query: ",
    )

    assert len(encoder.calls) == 1
    assert all(text.startswith("document: ") for text in encoder.calls[0])

    retriever = DenseRetriever(
        store,
        encoder=FakeEncoder(),
        cache_dir=tmp_path / "second",
        query_prefix="query: ",
    )
    retriever.retrieve("BM25", k=1)

    assert retriever.encoder.calls[-1][0] == "query: BM25"


def test_dense_reuses_cached_document_vectors(tmp_path):
    store = make_store()
    first_encoder = FakeEncoder()

    first = DenseRetriever(
        store,
        encoder=first_encoder,
        cache_dir=tmp_path,
    )

    assert first.cache_hit is False
    assert len(first_encoder.calls) == 1

    second_encoder = FakeEncoder()

    second = DenseRetriever(
        store,
        encoder=second_encoder,
        cache_dir=tmp_path,
    )

    assert second.cache_hit is True
    assert second_encoder.calls == []

    second.retrieve("BM25", k=1)

    # Only the query should be encoded on a cache hit.
    assert len(second_encoder.calls) == 1
    assert len(second_encoder.calls[0]) == 1


def test_dense_rebuilds_cache_when_corpus_changes(tmp_path):
    first_store = make_store()
    first_encoder = FakeEncoder()

    DenseRetriever(
        first_store,
        encoder=first_encoder,
        cache_dir=tmp_path,
    )

    changed_samples = [("BM25", "BM25 scores documents using term frequency and a changed corpus.")]
    second_store = make_store(changed_samples)
    second_encoder = FakeEncoder()

    second = DenseRetriever(
        second_store,
        encoder=second_encoder,
        cache_dir=tmp_path,
    )

    assert second.cache_hit is False
    assert len(second_encoder.calls) == 1


def test_dense_rejects_wrong_encoder_row_count(tmp_path):
    class BadEncoder:
        def encode(self, texts):
            return np.ones((1, 4), dtype=np.float32)

    with pytest.raises(ValueError, match="row count"):
        DenseRetriever(
            make_store(),
            encoder=BadEncoder(),
            cache_dir=tmp_path,
        )


def test_dense_rejects_non_finite_encoder_output(tmp_path):
    class BadEncoder:
        def encode(self, texts):
            return np.full((len(texts), 4), np.nan, dtype=np.float32)

    with pytest.raises(ValueError, match="finite"):
        DenseRetriever(
            make_store(),
            encoder=BadEncoder(),
            cache_dir=tmp_path,
        )


def test_dense_rejects_zero_vectors(tmp_path):
    class BadEncoder:
        def encode(self, texts):
            return np.zeros((len(texts), 4), dtype=np.float32)

    with pytest.raises(ValueError, match="non-zero"):
        DenseRetriever(
            make_store(),
            encoder=BadEncoder(),
            cache_dir=tmp_path,
        )


def test_dense_trace_contains_retrieval_metadata(tmp_path):
    retriever = DenseRetriever(
        make_store(),
        encoder=FakeEncoder(),
        cache_dir=tmp_path,
    )

    result = retriever.retrieve("BM25", k=1)

    assert len(result.trace) == 1
    assert result.trace[0].stage == "dense"
    assert result.trace[0].status == "ok"
    assert result.trace[0].detail["returned_hits"] == 1
    assert result.trace[0].detail["embedding_dim"] == 256


def test_dense_rejects_invalid_query_and_k(tmp_path):
    retriever = DenseRetriever(
        make_store(),
        encoder=FakeEncoder(),
        cache_dir=tmp_path,
    )

    with pytest.raises(ValueError):
        retriever.retrieve("  ", k=1)

    with pytest.raises(ValueError):
        retriever.retrieve("BM25", k=0)


def test_dense_supports_custom_retriever_name(tmp_path):
    retriever = DenseRetriever(
        make_store(),
        encoder=FakeEncoder(),
        cache_dir=tmp_path,
        name="dense_minilm",
    )

    result = retriever.retrieve("BM25", k=1)

    assert retriever.name == "dense_minilm"
    assert result.hits[0].stage == "dense_minilm"
    assert result.trace[0].stage == "dense_minilm"


@pytest.mark.parametrize("name", ["", " ", "\t", None, 123])
def test_dense_rejects_invalid_retriever_name(tmp_path, name):
    with pytest.raises(ValueError, match="name must be a non-empty string"):
        DenseRetriever(
            make_store(),
            encoder=FakeEncoder(),
            cache_dir=tmp_path,
            name=name,
        )


def test_importing_dense_does_not_load_sentence_transformers():
    code = (
        "import sys; "
        "import backend.app.core.dense; "
        "assert 'sentence_transformers' not in sys.modules"
    )

    subprocess.run(
        [sys.executable, "-c", code],
        check=True,
        capture_output=True,
        text=True,
    )
