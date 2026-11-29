from pathlib import Path
from time import perf_counter

from backend.app.core.bm25 import BM25Retriever
from backend.app.core.store import build_store

ROOT_DIR = Path(__file__).resolve().parents[1]
DOCS_DIR = ROOT_DIR / "data" / "docs"
QUERY_FILE = ROOT_DIR / "data" / "eval" / "smoke_queries.txt"

TOP_K = 3


def load_queries(path: Path) -> list[str]:
    """Load non-empty evaluation queries, ignoring comments."""
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def main() -> None:
    print("Building chunk store...")
    store = build_store(DOCS_DIR)

    print(f"Corpus: {store.describe()}")

    print("\nBuilding BM25 index...")
    start = perf_counter()
    retriever = BM25Retriever(store)
    index_time_ms = (perf_counter() - start) * 1000

    print(f"BM25 index built in {index_time_ms:.2f} ms")

    queries = load_queries(QUERY_FILE)

    print(f"\nRunning {len(queries)} evaluation queries...")

    for query_number, query in enumerate(queries, start=1):
        result = retriever.retrieve(query, k=TOP_K)

        print("\n" + "=" * 80)
        print(f"Query {query_number}: {query}")
        print("-" * 80)

        if not result.hits:
            print("No matching chunks found.")
            continue

        for hit in result.hits:
            chunk = store.get(hit.chunk_id)

            if chunk is None:
                continue

            print(f"\nRank: {hit.rank} | Score: {hit.score:.4f} | Document: {chunk.source}")
            print(f"Chunk ID: {hit.chunk_id}")
            print(f"Text: {chunk.contextual_text[:500]}")

        print(f"\nRetrieval latency: {result.trace[0].latency_ms:.2f} ms")


if __name__ == "__main__":
    main()
