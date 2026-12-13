"""Run one query through every retrieval variant and print hits and stage latency."""

import argparse
from pathlib import Path

from dotenv import load_dotenv

from backend.app.core.store import build_store
from backend.app.schemas.config import VARIANTS
from backend.app.services.pipeline import build_pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke test the retrieval variants.")
    parser.add_argument("query", nargs="?", default="How does reciprocal rank fusion work?")
    parser.add_argument("--variant", choices=list(VARIANTS), action="append")
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    store = build_store(ROOT_DIR / "data" / "docs")
    print(f"Query: {args.query}")

    for name in args.variant or VARIANTS:
        pipeline = build_pipeline(store, VARIANTS[name], cache_dir=ROOT_DIR / ".cache")
        result = pipeline.retrieve(args.query)
        print(f"\n=== {name} ===")

        for hit in result.hits:
            print(f"  {hit.rank}. {store.get(hit.chunk_id).source}  ({hit.score:.4f})")

        stages = ", ".join(f"{e.stage} {e.latency_ms:.1f} ms [{e.status}]" for e in result.trace)
        print(f"  {stages}")


if __name__ == "__main__":
    main()
