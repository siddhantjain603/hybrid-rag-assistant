"""Run retrieval variants over labelled queries and summarise the results."""

from collections import defaultdict
from time import perf_counter

import numpy as np

from backend.app.evaluation.datasets import Query
from backend.app.evaluation.metrics import bootstrap_ci, ndcg_at_k, recall_at_k, reciprocal_rank
from backend.app.services.pipeline import RetrievalPipeline

METRICS = ("recall@5", "mrr@5", "ndcg@5")


def ranked_units(pipeline: RetrievalPipeline, result) -> list[tuple[str, str]]:
    """What the generator would receive, in rank order.

    Parent-child variants are scored on the expanded parent passages, the others
    on the retrieved chunks.
    """
    if pipeline.config.use_parents:
        return [(passage.source, passage.text) for passage in result.context]

    chunks = [pipeline.store.get(hit.chunk_id) for hit in result.hits]
    return [(chunk.source, chunk.contextual_text) for chunk in chunks]


def evaluate(pipeline: RetrievalPipeline, queries: list[Query], k: int = 5) -> dict:
    """Failed queries score zero and are counted. HyDE fallbacks are counted too."""
    if not queries:
        raise ValueError("no queries to evaluate")

    scores = {name: [] for name in METRICS}
    totals: list[float] = []
    stages: dict[str, list[float]] = defaultdict(list)
    failed = fallbacks = 0

    for query in queries:
        start = perf_counter()

        try:
            result = pipeline.retrieve(query.text, k)
        except Exception as error:  # count it, keep evaluating
            failed += 1
            print(f"  {query.query_id} failed: {type(error).__name__}: {error}")

            for name in METRICS:
                scores[name].append(0.0)

            continue

        elapsed = (perf_counter() - start) * 1000
        correction = getattr(pipeline.generator, "latency_correction_ms", 0.0)
        totals.append(elapsed + correction)

        for event in result.trace:
            extra = correction if event.stage == "hyde" else 0.0
            stages[event.stage].append(event.latency_ms + extra)

            if event.detail.get("fallback"):
                fallbacks += 1
                print(f"  {query.query_id} HyDE fallback: {event.detail.get('reason')}")

        coverage = [query.covers(src, text) for src, text in ranked_units(pipeline, result)]
        scores["recall@5"].append(recall_at_k(coverage, query.gold_count, k))
        scores["mrr@5"].append(reciprocal_rank(coverage, k))
        scores["ndcg@5"].append(ndcg_at_k(coverage, query.gold_count, k))

    row = {"variant": pipeline.name, "queries": len(queries), "failed": failed}
    row["hyde_fallbacks"] = fallbacks

    for name in METRICS:
        low, high = bootstrap_ci(scores[name])
        row[name] = round(float(np.mean(scores[name])), 4)
        row[f"{name}_low"], row[f"{name}_high"] = round(low, 4), round(high, 4)

    for label, percentile in (("p50_ms", 50), ("p95_ms", 95)):
        row[label] = round(float(np.percentile(totals, percentile)), 1) if totals else None

    row["stage_p50_ms"] = ";".join(
        f"{stage}={np.percentile(values, 50):.1f}" for stage, values in stages.items()
    )

    return row
