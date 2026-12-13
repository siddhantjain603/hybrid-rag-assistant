import pytest

from backend.app.core.fusion import reciprocal_rank_fusion
from backend.app.core.interfaces import RetrievalHit


def ranking(*chunk_ids):
    return [
        RetrievalHit(cid, f"doc-{cid}", 1.0, rank, "x") for rank, cid in enumerate(chunk_ids, 1)
    ]


def test_rrf_matches_hand_calculation():
    fused = reciprocal_rank_fusion([ranking("a", "b", "c"), ranking("b", "d")])

    assert [hit.chunk_id for hit in fused] == ["b", "a", "d", "c"]
    assert fused[0].score == pytest.approx(1 / 62 + 1 / 61)
    assert fused[1].score == pytest.approx(1 / 61)
    assert [hit.rank for hit in fused] == [1, 2, 3, 4]
    assert {hit.stage for hit in fused} == {"rrf"}


def test_rrf_counts_a_duplicate_once_per_list_and_respects_top_n():
    fused = reciprocal_rank_fusion([ranking("a", "a"), ranking("b")], top_n=1)

    assert len(fused) == 1
    assert fused[0].score == pytest.approx(1 / 61)


def test_rrf_of_empty_rankings_is_empty():
    assert reciprocal_rank_fusion([[], []]) == []
