from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True)
class RetrievalHit:
    chunk_id: str
    doc_id: str
    score: float
    rank: int
    stage: str


@dataclass(frozen=True)
class TraceEvent:
    stage: str
    status: str  # "ok" | "skipped" | "error"
    latency_ms: float
    detail: dict = field(default_factory=dict)


@dataclass(frozen=True)
class RetrievalResult:
    hits: list[RetrievalHit]
    trace: list[TraceEvent]


@runtime_checkable
class Retriever(Protocol):
    name: str

    def retrieve(self, query: str, k: int) -> RetrievalResult: ...


def validate_query(query: str) -> str:
    if not isinstance(query, str) or not query.strip():
        raise ValueError("query must be a non-empty string")
    return query.strip()


def validate_k(k: int) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k <= 0:
        raise ValueError("k must be a positive integer")
    return k
