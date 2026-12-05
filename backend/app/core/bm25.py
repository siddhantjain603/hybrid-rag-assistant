import re
from collections import Counter, defaultdict
from math import log
from time import perf_counter

from backend.app.core.interfaces import (
    RetrievalHit,
    RetrievalResult,
    TraceEvent,
    validate_k,
    validate_query,
)
from backend.app.core.store import ChunkStore


def tokenize(text: str) -> list[str]:
    """Tokenize text while preserving complete identifiers and their parts."""
    normalized = text.casefold()

    # Preserve compound identifiers containing _, -, ., and /.
    tokens = re.findall(r"[a-z0-9]+(?:[_./-][a-z0-9]+)*", normalized)

    expanded_tokens: list[str] = []

    for token in tokens:
        expanded_tokens.append(token)

        # Also index individual components for partial-term matching.
        if any(separator in token for separator in "_./-"):
            expanded_tokens.extend(part for part in re.split(r"[_./-]", token) if part)

    return expanded_tokens


class BM25Retriever:
    name = "bm25"

    def __init__(
        self,
        store: ChunkStore,
        k1: float = 1.5,
        b: float = 0.75,
    ) -> None:
        if isinstance(k1, bool) or not isinstance(k1, (int, float)):
            raise ValueError("k1 must be a positive number")

        if isinstance(b, bool) or not isinstance(b, (int, float)):
            raise ValueError("b must be between zero and one")

        if k1 <= 0:
            raise ValueError("k1 must be greater than zero")

        if not 0 <= b <= 1:
            raise ValueError("b must be between zero and one")

        self.store = store
        self.k1 = float(k1)
        self.b = float(b)

        self._documents = [tokenize(chunk.contextual_text) for chunk in store.chunks]

        # Precompute term frequencies once during index construction.
        self._term_frequencies = [Counter(document) for document in self._documents]

        self._document_lengths = [len(document) for document in self._documents]

        self._average_document_length = sum(self._document_lengths) / len(self._document_lengths)

        self._document_frequencies: Counter[str] = Counter()
        self._inverted_index: dict[str, list[int]] = defaultdict(list)

        # Build document frequencies and the inverted index.
        for document_index, term_frequencies in enumerate(self._term_frequencies):
            for term in term_frequencies:
                self._document_frequencies[term] += 1
                self._inverted_index[term].append(document_index)

    def retrieve(self, query: str, k: int) -> RetrievalResult:
        query = validate_query(query)
        k = validate_k(k)

        start = perf_counter()
        query_terms = tokenize(query)

        if not query_terms:
            elapsed_ms = (perf_counter() - start) * 1000

            return RetrievalResult(
                hits=[],
                trace=[
                    TraceEvent(
                        stage=self.name,
                        status="skipped",
                        latency_ms=elapsed_ms,
                        detail={"reason": "query contains no searchable terms"},
                    )
                ],
            )

        query_frequencies = Counter(query_terms)
        scores: dict[int, float] = defaultdict(float)

        total_documents = len(self._documents)

        for term, query_frequency in query_frequencies.items():
            document_frequency = self._document_frequencies.get(term, 0)

            if document_frequency == 0:
                continue

            inverse_document_frequency = log(
                1 + (total_documents - document_frequency + 0.5) / (document_frequency + 0.5)
            )

            for document_index in self._inverted_index[term]:
                term_frequency = self._term_frequencies[document_index][term]
                document_length = self._document_lengths[document_index]

                length_normalization = self.k1 * (
                    1 - self.b + self.b * document_length / self._average_document_length
                )

                term_score = (
                    inverse_document_frequency
                    * term_frequency
                    * (self.k1 + 1)
                    / (term_frequency + length_normalization)
                )

                scores[document_index] += query_frequency * term_score

        ranked_results = sorted(
            scores.items(),
            key=lambda item: (-item[1], item[0]),
        )[:k]

        hits = [
            RetrievalHit(
                chunk_id=self.store.chunks[index].chunk_id,
                doc_id=self.store.chunks[index].doc_id,
                score=score,
                rank=rank,
                stage=self.name,
            )
            for rank, (index, score) in enumerate(ranked_results, start=1)
        ]

        elapsed_ms = (perf_counter() - start) * 1000

        return RetrievalResult(
            hits=hits,
            trace=[
                TraceEvent(
                    stage=self.name,
                    status="ok" if hits else "skipped",
                    latency_ms=elapsed_ms,
                    detail={
                        "query_terms": len(query_terms),
                        "matched_documents": len(scores),
                        "returned_hits": len(hits),
                    },
                )
            ],
        )
