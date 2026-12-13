"""Common orchestration: every variant is a Retriever built from a RagConfig."""

from dataclasses import dataclass, field
from pathlib import Path
from time import perf_counter

from backend.app.core.bm25 import BM25Retriever
from backend.app.core.context import ContextPassage, build_context
from backend.app.core.dense import DenseRetriever
from backend.app.core.fusion import reciprocal_rank_fusion
from backend.app.core.hyde import (
    HYDE_PROMPT,
    GroqGenerator,
    TextGenerator,
    hypothetical_passage,
)
from backend.app.core.interfaces import (
    RetrievalHit,
    RetrievalResult,
    Retriever,
    TraceEvent,
    validate_k,
    validate_query,
)
from backend.app.core.rerank import FlashRankReranker, Reranker, rerank_hits
from backend.app.core.store import ChunkStore
from backend.app.schemas.config import RagConfig


@dataclass(frozen=True)
class PipelineResult(RetrievalResult):
    context: list[ContextPassage] = field(default_factory=list)


class RetrievalPipeline:
    def __init__(
        self,
        store: ChunkStore,
        config: RagConfig,
        bm25: Retriever | None = None,
        dense: Retriever | None = None,
        reranker: Reranker | None = None,
        generator: TextGenerator | None = None,
    ) -> None:
        if config.retrieval != "dense" and bm25 is None:
            raise ValueError(f"{config.name} needs a BM25 retriever")

        if config.retrieval != "bm25" and dense is None:
            raise ValueError(f"{config.name} needs a dense retriever")

        if config.reranker and reranker is None:
            raise ValueError(f"{config.name} needs a reranker")

        if config.use_hyde and generator is None:
            raise ValueError(f"{config.name} needs a text generator")

        self.store = store
        self.config = config
        self.name = config.name
        self.bm25 = bm25
        self.dense = dense
        self.reranker = reranker
        self.generator = generator
        self.hyde_prompt = HYDE_PROMPT

    def retrieve(self, query: str, k: int | None = None) -> PipelineResult:
        query = validate_query(query)
        config = self.config
        k = validate_k(config.top_k if k is None else k)
        trace: list[TraceEvent] = []

        dense_query = query

        if config.use_hyde:
            dense_query, event = hypothetical_passage(query, self.generator, self.hyde_prompt)
            trace.append(event)

        # Fusion and reranking need a wider candidate pool than the final answer.
        narrows_later = config.retrieval == "hybrid" or config.reranker
        candidate_k = max(config.candidate_k, k) if narrows_later else k

        rankings: list[list[RetrievalHit]] = []

        if config.retrieval != "dense":
            result = self.bm25.retrieve(query, candidate_k)
            rankings.append(result.hits)
            trace.extend(result.trace)

        if config.retrieval != "bm25":
            result = self.dense.retrieve(dense_query, candidate_k)
            rankings.append(result.hits)
            trace.extend(result.trace)

        pool_k = max(config.fused_k, k)

        if config.retrieval == "hybrid":
            start = perf_counter()
            hits = reciprocal_rank_fusion(rankings, k=config.rrf_k, top_n=pool_k)
            trace.append(self._event("rrf", start, len(hits)))
        else:
            hits = rankings[0][:pool_k]

        if config.reranker:
            start = perf_counter()
            hits = rerank_hits(query, hits, self.store, self.reranker, top_n=k)
            trace.append(self._event("rerank", start, len(hits)))
        else:
            hits = hits[:k]

        start = perf_counter()
        context = build_context(
            hits,
            self.store,
            use_parents=config.use_parents,
            token_budget=config.context_token_budget,
        )
        trace.append(self._event("context", start, len(context)))

        return PipelineResult(hits=hits, trace=trace, context=context)

    @staticmethod
    def _event(stage: str, start: float, returned: int) -> TraceEvent:
        return TraceEvent(stage, "ok", (perf_counter() - start) * 1000, {"returned": returned})


def build_pipeline(
    store: ChunkStore,
    config: RagConfig,
    cache_dir: str | Path = ".cache",
    generator: TextGenerator | None = None,
) -> RetrievalPipeline:
    """Wire a variant to the real models. Models load lazily on first use."""
    cache_dir = Path(cache_dir)
    bm25 = dense = reranker = None

    if config.retrieval != "dense":
        bm25 = BM25Retriever(store)

    if config.retrieval != "bm25":
        dense = DenseRetriever(
            store,
            model_name=config.embedding_model,
            cache_dir=cache_dir / "embeddings",
            query_prefix=config.query_prefix,
        )

    if config.reranker:
        reranker = FlashRankReranker(config.reranker, cache_dir=cache_dir / "flashrank")

    if config.use_hyde and generator is None:
        generator = GroqGenerator()

    return RetrievalPipeline(store, config, bm25, dense, reranker, generator)
