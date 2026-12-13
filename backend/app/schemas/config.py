"""Typed configuration for the eight retrieval variants."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from backend.app.core.fusion import RRF_K
from backend.app.core.rerank import MINILM_L12, TINYBERT

MINILM_EMBEDDING = "sentence-transformers/all-MiniLM-L6-v2"
BGE_EMBEDDING = "BAAI/bge-small-en-v1.5"
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class RagConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str
    retrieval: Literal["bm25", "dense", "hybrid"] = "hybrid"
    embedding_model: str = MINILM_EMBEDDING
    query_prefix: str = ""
    reranker: str | None = None
    use_hyde: bool = False
    use_parents: bool = False
    candidate_k: int = Field(default=50, gt=0)
    fused_k: int = Field(default=20, gt=0)
    top_k: int = Field(default=5, gt=0)
    rrf_k: int = Field(default=RRF_K, gt=0)
    context_token_budget: int = Field(default=2000, gt=0)

    @model_validator(mode="after")
    def check_combination(self) -> "RagConfig":
        if self.use_hyde and self.retrieval == "bm25":
            raise ValueError("HyDE needs dense retrieval")

        return self


VARIANTS: dict[str, RagConfig] = {
    config.name: config
    for config in (
        RagConfig(name="bm25", retrieval="bm25"),
        RagConfig(name="dense-minilm", retrieval="dense"),
        RagConfig(
            name="dense-bge",
            retrieval="dense",
            embedding_model=BGE_EMBEDDING,
            query_prefix=BGE_QUERY_PREFIX,
        ),
        RagConfig(name="hybrid-rrf"),
        RagConfig(name="hybrid-tinybert", reranker=TINYBERT),
        RagConfig(name="hybrid-minilm-l12", reranker=MINILM_L12),
        RagConfig(name="hybrid-parent-child", reranker=MINILM_L12, use_parents=True),
        RagConfig(name="hybrid-hyde", use_hyde=True),
    )
}
