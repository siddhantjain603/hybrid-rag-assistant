import pytest
from pydantic import ValidationError

from backend.app.core.context import build_context
from backend.app.core.hyde import hypothetical_passage
from backend.app.core.interfaces import RetrievalHit, Retriever
from backend.app.core.parent_child import ChildChunk, ParentChunk
from backend.app.core.rerank import rerank_hits
from backend.app.core.store import ChunkStore
from backend.app.schemas.config import VARIANTS, RagConfig
from backend.app.services.pipeline import RetrievalPipeline
from backend.tests.fakes import FakeRetriever, make_store


class ReverseReranker:
    """Prefers later passages, so reordering is observable."""

    def score(self, query, passages):
        return [float(index) for index in range(len(passages))]


class FakeGenerator:
    def __init__(self, reply="hypothetical passage", error=None):
        self.reply = reply
        self.error = error
        self.calls = 0

    def generate(self, prompt):
        self.calls += 1

        if self.error:
            raise self.error

        return self.reply


class RecordingRetriever(FakeRetriever):
    def __init__(self, chunk_ids):
        super().__init__(chunk_ids)
        self.queries = []

    def retrieve(self, query, k):
        self.queries.append(query)
        return super().retrieve(query, k)


def with_parents(store):
    parents = [
        ParentChunk(c.doc_id, c.parent_id, c.source, c.heading_path, c.text, c.token_count, 0, 1)
        for c in store.chunks
    ]
    return ChunkStore(list(store.chunks), parents=parents, corpus_hash="test")


def make_pipeline(name, store=None, generator=None):
    store = store or with_parents(make_store())
    ids = [chunk.chunk_id for chunk in store.chunks]
    return RetrievalPipeline(
        store,
        VARIANTS[name],
        bm25=RecordingRetriever(ids),
        dense=RecordingRetriever(ids[::-1]),
        reranker=ReverseReranker(),
        generator=generator or FakeGenerator(),
    )


@pytest.mark.parametrize("name", list(VARIANTS))
def test_every_variant_is_a_retriever_with_stage_latency(name):
    pipeline = make_pipeline(name)
    result = pipeline.retrieve("rank fusion")

    assert isinstance(pipeline, Retriever)
    assert len(result.hits) == 5
    assert [hit.rank for hit in result.hits] == [1, 2, 3, 4, 5]
    assert result.context
    assert result.trace[-1].stage == "context"
    assert all(event.latency_ms >= 0 for event in result.trace)


def test_eight_variants_are_defined():
    assert len(VARIANTS) == 8


def test_reranking_changes_the_order():
    plain = make_pipeline("hybrid-rrf").retrieve("q")
    reranked = make_pipeline("hybrid-tinybert").retrieve("q")

    assert [h.chunk_id for h in plain.hits] != [h.chunk_id for h in reranked.hits]
    assert "rerank" in [event.stage for event in reranked.trace]


def test_hyde_changes_only_the_dense_query_with_one_call():
    generator = FakeGenerator()
    pipeline = make_pipeline("hybrid-hyde", generator=generator)
    pipeline.retrieve("what is rrf")

    assert generator.calls == 1
    assert pipeline.bm25.queries == ["what is rrf"]
    assert pipeline.dense.queries == ["hypothetical passage"]


@pytest.mark.parametrize(
    "generator",
    [FakeGenerator(error=TimeoutError()), FakeGenerator(reply="   ")],
)
def test_hyde_falls_back_to_the_question(generator):
    text, event = hypothetical_passage("what is rrf", generator)

    assert text == "what is rrf"
    assert event.status == "error"
    assert event.detail["fallback"] is True
    assert generator.calls == 1


def sibling_store():
    """Three children; the first two share one parent."""

    def child(cid, pid):
        return ChildChunk("d", cid, pid, "s.md", ("H",), f"text {cid}", 10, 0, 1)

    def parent(pid, tokens):
        return ParentChunk("d", pid, "s.md", ("H",), f"parent {pid}", tokens, 0, 1)

    return ChunkStore(
        [child("c1", "p1"), child("c2", "p1"), child("c3", "p2")],
        parents=[parent("p1", 100), parent("p2", 30)],
    )


def hits(*ids):
    return [RetrievalHit(cid, "d", 1.0, rank, "x") for rank, cid in enumerate(ids, 1)]


def test_parent_expansion_deduplicates_and_keeps_rank_order():
    passages = build_context(hits("c1", "c3", "c2"), sibling_store(), use_parents=True)

    assert [p.passage_id for p in passages] == ["p1", "p2"]
    assert passages[0].chunk_ids == ("c1", "c2")


def test_context_respects_the_token_budget():
    passages = build_context(hits("c1", "c3"), sibling_store(), use_parents=True, token_budget=50)

    assert [p.passage_id for p in passages] == ["p2"]


def test_rerank_rejects_wrong_score_count():
    class Broken:
        def score(self, query, passages):
            return []

    store = sibling_store()

    with pytest.raises(ValueError):
        rerank_hits("q", hits("c1"), store, Broken())


def test_config_rejects_hyde_without_dense_retrieval():
    with pytest.raises(ValidationError):
        RagConfig(name="bad", retrieval="bm25", use_hyde=True)


def test_pipeline_requires_its_components():
    with pytest.raises(ValueError):
        RetrievalPipeline(make_store(), VARIANTS["hybrid-rrf"])
