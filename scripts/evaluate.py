"""Evaluate all retrieval variants and write results/ablation_<split>.csv and .png.

uv run python -m scripts.evaluate                      # dev split, both corpora
uv run python -m scripts.evaluate --corpus custom      # quicker
uv run python -m scripts.evaluate --split test         # final run only
"""

import argparse
import csv
import hashlib
import json
import random
import time
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

from backend.app.core.hyde import GroqGenerator
from backend.app.core.store import build_store
from backend.app.evaluation.datasets import custom_queries, download_scifact, load_scifact
from backend.app.evaluation.runner import METRICS, evaluate
from backend.app.schemas.config import VARIANTS
from backend.app.services.pipeline import build_pipeline

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD = ROOT_DIR / "data" / "eval" / "gold.jsonl"
SCIENCE_HYDE_PROMPT = (
    "Write a short passage of about 60 words from a scientific paper abstract that "
    "addresses this claim. Return only the passage.\n\nClaim: {question}"
)


class CachedGenerator:
    """Disk-cached HyDE passages with backoff, so reruns do not spend quota."""

    def __init__(
        self, inner: GroqGenerator, path: Path, pauses=(5, 20, 60), spacing: float = 0.0
    ) -> None:
        self.inner, self.path, self.pauses = inner, path, pauses
        # Minimum seconds between two real calls, to stay under a tokens-per-minute limit.
        self.spacing = spacing
        self._last_call = 0.0
        self.cache = json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
        # Added to the measured latency: a cache hit costs what the original call did,
        # and rate-limit pauses do not count.
        self.latency_correction_ms = 0.0

    def generate(self, prompt: str) -> str:
        # Changed generation options must not reuse old passages.
        options = getattr(self.inner, "options", {})
        model = f"{self.inner.model} {options}" if options else self.inner.model
        key = hashlib.sha256(f"{model}\n{prompt}".encode()).hexdigest()
        start = perf_counter()
        self.latency_correction_ms = 0.0
        entry = self.cache.get(key)

        # Entries without a timing (older caches) are fetched again.
        if isinstance(entry, dict):
            self.latency_correction_ms = entry["ms"] - (perf_counter() - start) * 1000
            return entry["text"]

        wait = self.spacing - (time.monotonic() - self._last_call)

        if wait > 0:
            time.sleep(wait)

        for pause in (*self.pauses, None):
            self._last_call = time.monotonic()
            attempt = perf_counter()

            try:
                text = self.inner.generate(prompt)
                break
            except Exception as error:
                if pause is None or type(error).__name__ != "RateLimitError":
                    raise

                # A daily limit does not clear in a minute, so pausing only wastes time.
                if "per day" in str(error).lower():
                    raise

                time.sleep(pause)

        call_ms = (perf_counter() - attempt) * 1000
        self.latency_correction_ms = call_ms - (perf_counter() - start) * 1000

        if text.strip():
            self.cache[key] = {"text": text, "ms": round(call_ms, 1)}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.cache), encoding="utf-8")

        return text


def save_chart(rows: list[dict], path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    corpora = list(dict.fromkeys(row["corpus"] for row in rows))
    figure, axes = plt.subplots(
        len(corpora), len(METRICS), figsize=(15, 4.5 * len(corpora)), squeeze=False, sharey=True
    )

    for line, corpus in zip(axes, corpora, strict=True):
        subset = [row for row in rows if row["corpus"] == corpus]

        for axis, metric in zip(line, METRICS, strict=True):
            values = [row[metric] for row in subset]
            errors = [
                [max(row[metric] - row[f"{metric}_low"], 0) for row in subset],
                [max(row[f"{metric}_high"] - row[metric], 0) for row in subset],
            ]
            axis.barh([row["variant"] for row in subset], values, xerr=errors, color="#4C72B0")
            axis.set_title(f"{corpus}: {metric} (95% CI)")
            axis.set_xlim(0, 1)

    axes[0][0].invert_yaxis()
    figure.tight_layout()
    figure.savefig(path, dpi=130)


def save_csv(rows: list[dict], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def load_finished(path: Path, split: str, gold_hash: str) -> dict:
    """Rows of an interrupted run that are still valid, keyed by (corpus, variant)."""
    if not path.exists():
        return {}

    numbers = [f"{metric}{suffix}" for metric in METRICS for suffix in ("", "_low", "_high")]

    with path.open(encoding="utf-8", newline="") as handle:
        rows = [
            row
            for row in csv.DictReader(handle)
            if row["split"] == split and row["gold_sha256"] == gold_hash
        ]

    for row in rows:
        row.update({name: float(row[name]) for name in numbers})

    return {(row["corpus"], row["variant"]): row for row in rows}


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the retrieval ablation.")
    parser.add_argument("--corpus", choices=["custom", "scifact", "all"], default="all")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--variant", choices=list(VARIANTS), action="append")
    parser.add_argument("--limit", type=int, help="first N queries only, for a quick check")
    parser.add_argument(
        "--scifact-dev-sample",
        type=int,
        default=100,
        help="seeded sample of the SciFact dev queries (test always runs in full)",
    )
    parser.add_argument(
        "--resume", action="store_true", help="keep variants an interrupted run already saved"
    )
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    cache_dir = ROOT_DIR / ".cache"
    results = ROOT_DIR / "results"
    results.mkdir(exist_ok=True)
    corpora = ["custom", "scifact"] if args.corpus == "all" else [args.corpus]
    rows = []
    loaded = {}

    # Load every corpus first, so a failed download stops the run before any work.
    for corpus in corpora:
        if corpus == "custom":
            store = build_store(ROOT_DIR / "data" / "docs")
            queries = custom_queries(GOLD, args.split)
        else:
            store, queries = load_scifact(download_scifact(cache_dir), args.split)

            if args.split == "dev":
                size = min(args.scifact_dev_sample, len(queries))
                queries = random.Random(42).sample(queries, size)

        loaded[corpus] = (store, queries[: args.limit])

    # A partial run must not overwrite the full report.
    partial = args.limit or args.variant or args.corpus != "all"
    stem = f"ablation_{args.split}" + ("_partial" if partial else "")
    gold_hash = hashlib.sha256(GOLD.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]
    finished = load_finished(results / f"{stem}.csv", args.split, gold_hash) if args.resume else {}

    for corpus, (store, queries) in loaded.items():
        for name in args.variant or VARIANTS:
            done = finished.get((corpus, name))

            # A row with HyDE fallbacks is incomplete, so it is run again.
            if done and int(done["queries"]) == len(queries) and not int(done["hyde_fallbacks"]):
                print(f"[{corpus}] {name}: already done")
                rows.append(done)
                save_csv(rows, results / f"{stem}.csv")
                continue

            config = VARIANTS[name]
            generator = None

            if config.use_hyde:
                generator = CachedGenerator(GroqGenerator(), cache_dir / "hyde.json")

            print(f"[{corpus}] {name}: {len(queries)} queries")
            pipeline = build_pipeline(store, config, cache_dir=cache_dir, generator=generator)

            if corpus == "scifact":
                pipeline.hyde_prompt = SCIENCE_HYDE_PROMPT

            # Load models outside the timed loop. No LLM call for the warm-up.
            for part in (pipeline.dense, pipeline.bm25):
                if part is not None:
                    part.retrieve("warm up", 1)

            if pipeline.reranker is not None:
                pipeline.reranker.score("warm up", ["warm up"])

            row = {"corpus": corpus, "split": args.split, **evaluate(pipeline, queries)}
            row["gold_sha256"] = gold_hash
            rows.append(row)
            print(
                f"  recall@5={row['recall@5']} mrr@5={row['mrr@5']} ndcg@5={row['ndcg@5']} "
                f"p50={row['p50_ms']}ms failed={row['failed']}"
            )
            # Saved after every variant, so a later crash keeps the finished ones.
            save_csv(rows, results / f"{stem}.csv")

    save_chart(rows, results / f"{stem}.png")
    print(f"Wrote results/{stem}.csv and results/{stem}.png")


if __name__ == "__main__":
    main()
