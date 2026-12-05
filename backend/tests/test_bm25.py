import pytest

from backend.app.core.bm25 import BM25Retriever, tokenize
from backend.app.core.parent_child import ChildChunk
from backend.app.core.store import ChunkStore


def make_chunk(
    chunk_id: str,
    text: str,
    doc_id: str = "test-doc",
) -> ChildChunk:
    return ChildChunk(
        doc_id=doc_id,
        chunk_id=chunk_id,
        parent_id=f"{doc_id}_parent",
        source="test.md",
        heading_path=("Retrieval",),
        text=text,
        token_count=len(text.split()),
        char_start=0,
        char_end=len(text),
    )


@pytest.fixture
def store():
    return ChunkStore(
        chunks=[
            make_chunk(
                "chunk-1",
                "BM25 k1 controls term frequency saturation",
            ),
            make_chunk(
                "chunk-2",
                "BM25 b controls document length normalization",
            ),
            make_chunk(
                "chunk-3",
                "CACHE_DISTANCE_THRESHOLD controls cache behavior",
                doc_id="cache-doc",
            ),
        ]
    )


def test_tokenize_preserves_identifiers_and_components():
    assert tokenize("CACHE_DISTANCE_THRESHOLD") == [
        "cache_distance_threshold",
        "cache",
        "distance",
        "threshold",
    ]


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        (
            "all-MiniLM-L6-v2",
            ["all-minilm-l6-v2", "all", "minilm", "l6", "v2"],
        ),
        (
            "text_embedding-3.small",
            ["text_embedding-3.small", "text", "embedding", "3", "small"],
        ),
        (
            "api/v1.2",
            ["api/v1.2", "api", "v1", "2"],
        ),
    ],
)
def test_tokenize_preserves_compound_identifiers_and_components(text, expected):
    assert tokenize(text) == expected


def test_tokenize_is_case_insensitive():
    assert tokenize("BM25 bm25 Bm25") == ["bm25", "bm25", "bm25"]


def test_retriever_returns_relevant_chunk(store):
    retriever = BM25Retriever(store)

    result = retriever.retrieve("k1 saturation", k=2)

    assert result.hits
    assert result.hits[0].chunk_id == "chunk-1"
    assert result.hits[0].rank == 1
    assert result.hits[0].stage == "bm25"


def test_retriever_matches_identifier_components(store):
    retriever = BM25Retriever(store)

    result = retriever.retrieve("DISTANCE", k=3)

    assert result.hits
    assert result.hits[0].chunk_id == "chunk-3"


def test_retriever_returns_empty_result_for_unmatched_query(store):
    retriever = BM25Retriever(store)

    result = retriever.retrieve("nonexistentterm", k=3)

    assert result.hits == []
    assert result.trace[0].status == "skipped"


def test_retriever_returns_at_most_k_hits(store):
    retriever = BM25Retriever(store)

    result = retriever.retrieve("BM25", k=1)

    assert len(result.hits) <= 1


def test_retriever_ranks_ties_by_original_chunk_order():
    tied_store = ChunkStore(
        chunks=[
            make_chunk("first", "BM25 retrieval"),
            make_chunk("second", "BM25 retrieval"),
        ]
    )

    retriever = BM25Retriever(tied_store)
    result = retriever.retrieve("BM25", k=2)

    assert [hit.chunk_id for hit in result.hits] == [
        "first",
        "second",
    ]


@pytest.mark.parametrize("query", ["", "   ", None])
def test_retriever_rejects_invalid_query(store, query):
    retriever = BM25Retriever(store)

    with pytest.raises(ValueError):
        retriever.retrieve(query, k=3)


@pytest.mark.parametrize("k", [0, -1, True, 1.5])
def test_retriever_rejects_invalid_k(store, k):
    retriever = BM25Retriever(store)

    with pytest.raises(ValueError):
        retriever.retrieve("BM25", k=k)


@pytest.mark.parametrize(
    ("k1", "b"),
    [
        (0, 0.75),
        (-1, 0.75),
        (1.5, -0.1),
        (1.5, 1.1),
    ],
)
def test_retriever_rejects_invalid_parameters(store, k1, b):
    with pytest.raises(ValueError):
        BM25Retriever(store, k1=k1, b=b)
