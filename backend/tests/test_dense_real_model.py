import numpy as np
import pytest

from backend.app.core.dense import DenseRetriever
from backend.app.core.store import build_store


@pytest.mark.slow
def test_real_minilm_dense_retrieval_and_cache(tmp_path):
    from pathlib import Path

    root_dir = Path(__file__).resolve().parents[2]
    store = build_store(root_dir / "data" / "docs")

    first = DenseRetriever(
        store,
        cache_dir=tmp_path,
    )

    assert first.cache_hit is False
    assert first._embedding_dim == 384

    result = first.retrieve(
        "How does BM25 use term frequency and inverse document frequency?",
        k=5,
    )

    assert result.hits
    assert len(result.hits) <= 5
    assert result.hits[0].rank == 1
    assert all(np.isfinite(hit.score) for hit in result.hits)

    second = DenseRetriever(
        store,
        cache_dir=tmp_path,
    )

    assert second.cache_hit is True
