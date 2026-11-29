from pathlib import Path
from statistics import median
from time import perf_counter

from backend.app.core.bm25 import BM25Retriever
from backend.app.core.dense import DenseRetriever
from backend.app.core.store import build_store

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "data" / "docs"
QUERY_FILE = ROOT_DIR / "data" / "eval" / "smoke_queries.txt"
CACHE_DIR = ROOT_DIR / ".cache" / "embeddings"

TOP_K = 3


def load_queries(path: Path) -> list[str]:
    """Load non-empty evaluation queries, ignoring comments."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def percentile(values: list[float], percentile_rank: float) -> float:
    """Calculate a percentile using linear interpolation."""
    if not values:
        return 0.0

    ordered = sorted(values)

    if len(ordered) == 1:
        return ordered[0]

    position = (len(ordered) - 1) * percentile_rank
    lower_index = int(position)
    upper_index = min(lower_index + 1, len(ordered) - 1)
    weight = position - lower_index

    return ordered[lower_index] * (1 - weight) + ordered[upper_index] * weight


def print_results(label: str, result, store) -> None:
    print(f"\n{label}")

    if not result.hits:
        print("  No matching chunks found.")
        return

    for hit in result.hits:
        chunk = store.get(hit.chunk_id)

        if chunk is None:
            continue

        print(f"  Rank {hit.rank} | Score: {hit.score:.4f} | Source: {chunk.source}")
        print(f"  Chunk: {chunk.chunk_id}")
        print(f"  Text: {chunk.contextual_text[:250].replace(chr(10), ' ')}")


def print_latency_summary(label: str, values: list[float]) -> None:
    if not values:
        print(f"{label}: no measurements")
        return

    print(
        f"{label}: "
        f"p50={median(values):.2f} ms | "
        f"p95={percentile(values, 0.95):.2f} ms | "
        f"min={min(values):.2f} ms | "
        f"max={max(values):.2f} ms"
    )


def main() -> None:
    print("Building shared chunk store...")
    store_start = perf_counter()
    store = build_store(DOCS_DIR)
    store_time_ms = (perf_counter() - store_start) * 1000

    print(f"Store built in {store_time_ms:.2f} ms")
    print(f"Corpus: {store.describe()}")

    print("\nBuilding BM25 index...")
    bm25_start = perf_counter()
    bm25 = BM25Retriever(store)
    bm25_index_time_ms = (perf_counter() - bm25_start) * 1000
    print(f"BM25 index built in {bm25_index_time_ms:.2f} ms")

    print("\nBuilding Dense index...")
    dense_start = perf_counter()
    dense = DenseRetriever(
        store,
        cache_dir=CACHE_DIR,
    )
    dense_index_time_ms = (perf_counter() - dense_start) * 1000

    print(f"Dense index initialized in {dense_index_time_ms:.2f} ms")
    print(f"Dense embedding cache: {'HIT' if dense.cache_hit else 'MISS'}")
    print(f"Embedding dimension: {dense._embedding_dim}")

    print("\nWarming up Dense model...")
    warmup_start = perf_counter()
    dense.retrieve("warm-up query", k=1)
    warmup_time_ms = (perf_counter() - warmup_start) * 1000
    print(f"Dense model warm-up: {warmup_time_ms:.2f} ms")

    queries = load_queries(QUERY_FILE)

    print(f"\nRunning {len(queries)} evaluation queries...")
    bm25_latencies: list[float] = []
    dense_latencies: list[float] = []

    for query_number, query in enumerate(queries, start=1):
        bm25_result = bm25.retrieve(query, k=TOP_K)
        dense_result = dense.retrieve(query, k=TOP_K)

        bm25_latencies.append(bm25_result.trace[0].latency_ms)
        dense_latencies.append(dense_result.trace[0].latency_ms)

        print("\n" + "=" * 100)
        print(f"Query {query_number}: {query}")

        print_results("BM25 results:", bm25_result, store)
        print_results("Dense results:", dense_result, store)

        print(
            f"\nLatency | BM25: {bm25_result.trace[0].latency_ms:.2f} ms | "
            f"Dense: {dense_result.trace[0].latency_ms:.2f} ms"
        )

    print("\n" + "=" * 100)
    print("RETRIEVAL SUMMARY")
    print(f"Queries evaluated: {len(queries)}")
    print_latency_summary("BM25 latency", bm25_latencies)
    print_latency_summary("Dense latency", dense_latencies)
    print(f"BM25 index construction: {bm25_index_time_ms:.2f} ms")
    print(f"Dense index initialization: {dense_index_time_ms:.2f} ms")
    print(f"Dense cache status: {'HIT' if dense.cache_hit else 'MISS'}")


if __name__ == "__main__":
    main()
