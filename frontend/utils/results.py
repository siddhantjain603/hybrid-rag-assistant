"""Read the evaluation CSVs in results/ for the Results page."""

import csv
from pathlib import Path

RESULTS_DIR = Path(__file__).resolve().parents[2] / "results"
CORPUS_LABELS = {"custom": "Custom corpus", "scifact": "BEIR SciFact"}


def read_rows(name: str) -> list[dict]:
    """Rows of results/<name>, or an empty list when the file is not there."""
    path = RESULTS_DIR / name

    if not path.exists():
        return []

    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def interval(row: dict, metric: str) -> str:
    """'0.66 (0.50-0.82)', or a dash if the value is missing."""
    try:
        value, low, high = (float(row[f"{metric}{suffix}"]) for suffix in ("", "_low", "_high"))
    except (KeyError, ValueError):
        return "-"

    return f"{value:.2f} ({low:.2f}-{high:.2f})"


def retrieval_table(rows: list[dict], corpus: str) -> list[dict]:
    """One display row per variant for one corpus, in file order."""
    return [
        {
            "Variant": row["variant"],
            "Recall@5": interval(row, "recall@5"),
            "MRR@5": interval(row, "mrr@5"),
            "nDCG@5": interval(row, "ndcg@5"),
            "p50 ms": f"{float(row['p50_ms']):.1f}",
            "Failed": int(row["failed"]) + int(row.get("hyde_fallbacks") or 0),
        }
        for row in rows
        if row["corpus"] == corpus
    ]


def mrr_by_variant(rows: list[dict], corpus: str) -> dict[str, float]:
    return {row["variant"]: float(row["mrr@5"]) for row in rows if row["corpus"] == corpus}
