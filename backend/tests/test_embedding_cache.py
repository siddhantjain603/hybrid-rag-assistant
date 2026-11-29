import numpy as np
import pytest

from backend.app.core.embedding_cache import EmbeddingCache


@pytest.fixture
def cache(tmp_path):
    return EmbeddingCache(tmp_path)


def test_cache_round_trip(cache):
    chunk_ids = ["chunk-1", "chunk-2"]
    vectors = np.array(
        [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]],
        dtype=np.float32,
    )
    key = cache.make_key("corpus-a", "model-a", "passage: ")

    cache.save(key, chunk_ids, vectors)

    loaded = cache.load(key, chunk_ids, expected_dim=3)

    assert loaded is not None
    np.testing.assert_allclose(loaded, vectors)


def test_cache_key_changes_with_configuration():
    base = EmbeddingCache.make_key("corpus-a", "model-a", "passage: ")

    assert base != EmbeddingCache.make_key("corpus-b", "model-a", "passage: ")
    assert base != EmbeddingCache.make_key("corpus-a", "model-b", "passage: ")
    assert base != EmbeddingCache.make_key("corpus-a", "model-a", "different prefix: ")


def test_cache_miss_for_unknown_key(cache):
    assert cache.load("unknown-key", ["chunk-1"]) is None


def test_cache_miss_for_different_chunk_ids(cache):
    key = cache.make_key("corpus-a", "model-a", "")
    cache.save(key, ["chunk-1"], np.array([[0.1, 0.2]], dtype=np.float32))

    assert cache.load(key, ["different-chunk"]) is None


def test_cache_miss_for_wrong_dimension(cache):
    key = cache.make_key("corpus-a", "model-a", "")
    cache.save(key, ["chunk-1"], np.array([[0.1, 0.2]], dtype=np.float32))

    assert cache.load(key, ["chunk-1"], expected_dim=3) is None


def test_corrupted_cache_is_a_cache_miss(cache):
    key = cache.make_key("corpus-a", "model-a", "")
    cache._cache_path(key).write_bytes(b"not a valid npz file")

    assert cache.load(key, ["chunk-1"]) is None


@pytest.mark.parametrize(
    "vectors, chunk_ids",
    [
        (np.array([0.1, 0.2]), ["chunk-1"]),
        (np.array([[0.1, 0.2]]), ["chunk-1", "chunk-2"]),
        (np.empty((1, 0)), ["chunk-1"]),
        (np.array([[np.nan, 0.2]]), ["chunk-1"]),
        (np.array([[np.inf, 0.2]]), ["chunk-1"]),
    ],
)
def test_save_rejects_invalid_vectors(cache, vectors, chunk_ids):
    with pytest.raises(ValueError):
        cache.save("test-key", chunk_ids, vectors)
