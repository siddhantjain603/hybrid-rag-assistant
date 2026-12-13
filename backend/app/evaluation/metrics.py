"""Retrieval metrics over gold evidence, with seeded bootstrap intervals.

A query has a list of gold items. Each ranked result is described by the set of
gold item indexes it covers, so several chunks covering one item never count twice.
"""

from collections.abc import Sequence
from math import log2

import numpy as np

Coverage = Sequence[set[int]]


def recall_at_k(coverage: Coverage, total: int, k: int) -> float:
    found = set().union(*coverage[:k]) if coverage[:k] else set()
    return len(found) / total


def reciprocal_rank(coverage: Coverage, k: int) -> float:
    for rank, items in enumerate(coverage[:k], start=1):
        if items:
            return 1.0 / rank

    return 0.0


def ndcg_at_k(coverage: Coverage, total: int, k: int) -> float:
    """Binary nDCG: a rank gains 1 for each gold item it is the first to cover."""
    seen: set[int] = set()
    dcg = 0.0

    for rank, items in enumerate(coverage[:k], start=1):
        dcg += len(items - seen) / log2(rank + 1)
        seen |= items

    ideal = sum(1.0 / log2(rank + 1) for rank in range(1, min(total, k) + 1))

    # One result can cover several items, which may exceed the one-item-per-rank ideal.
    return min(dcg / ideal, 1.0)


def bootstrap_ci(
    values: Sequence[float], seed: int = 42, resamples: int = 2000, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean."""
    if not values:
        raise ValueError("values must not be empty")

    data = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = data[rng.integers(0, len(data), size=(resamples, len(data)))].mean(axis=1)
    tail = (1.0 - level) / 2 * 100

    return float(np.percentile(means, tail)), float(np.percentile(means, 100 - tail))
