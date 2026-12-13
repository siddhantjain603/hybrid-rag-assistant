import json
from math import log2
from pathlib import Path

import pytest

from backend.app.core.store import build_store
from backend.app.evaluation.datasets import custom_queries, load_scifact, read_gold
from backend.app.evaluation.metrics import bootstrap_ci, ndcg_at_k, recall_at_k, reciprocal_rank
from backend.app.evaluation.runner import evaluate
from backend.tests.test_pipeline import make_pipeline
from scripts.evaluate import CachedGenerator

ROOT = Path(__file__).resolve().parents[2]
GOLD = ROOT / "data" / "eval" / "gold.jsonl"


def test_metrics_match_hand_calculation():
    coverage = [set(), {0}, {0}, {1}]

    assert recall_at_k(coverage, total=2, k=3) == 0.5
    assert recall_at_k(coverage, total=2, k=4) == 1.0
    assert reciprocal_rank(coverage, k=5) == 0.5
    assert reciprocal_rank(coverage, k=1) == 0.0
    expected = (1 / log2(3) + 1 / log2(5)) / (1 + 1 / log2(3))
    assert ndcg_at_k(coverage, total=2, k=5) == pytest.approx(expected)


def test_bootstrap_is_seeded_and_brackets_the_mean():
    values = [0.0, 1.0, 1.0, 1.0]
    low, high = bootstrap_ci(values)

    assert (low, high) == bootstrap_ci(values)
    assert low <= 0.75 <= high


def test_gold_set_size_and_unique_ids():
    rows = read_gold(GOLD)

    assert 40 <= sum(bool(row["evidence"]) for row in rows) <= 60
    assert len({row["id"] for row in rows}) == len(rows)
    assert {row["split"] for row in rows} == {"dev", "test"}


def test_every_evidence_span_fits_inside_a_chunk():
    store = build_store(ROOT / "data" / "docs")

    for split in ("dev", "test"):
        for query in custom_queries(GOLD, split):
            found = set()

            for chunk in store.chunks:
                found |= query.covers(chunk.source, chunk.text)

            assert len(found) == query.gold_count, query.query_id


def test_failed_queries_are_counted_as_zero():
    pipeline = make_pipeline("bm25")

    def broken(query, k=None):
        raise RuntimeError("boom")

    pipeline.retrieve = broken
    row = evaluate(pipeline, custom_queries(GOLD, "dev")[:3])

    assert row["failed"] == 3
    assert row["recall@5"] == 0.0


def test_scifact_loader(tmp_path):
    (tmp_path / "qrels").mkdir()
    (tmp_path / "corpus.jsonl").write_text(json.dumps({"_id": "7", "title": "T", "text": "body"}))
    (tmp_path / "queries.jsonl").write_text(json.dumps({"_id": "1", "text": "claim"}))
    (tmp_path / "qrels" / "test.tsv").write_text("query-id\tcorpus-id\tscore\n1\t7\t1\n")

    store, queries = load_scifact(tmp_path, "test")

    assert store.get("7").text == "T\nbody"
    assert queries[0].covers("7", "") == {0}


def test_hyde_cache_hit_keeps_the_original_latency(tmp_path):
    class Inner:
        model = "fake"
        calls = 0

        def generate(self, prompt):
            self.calls += 1
            return "passage"

    inner = Inner()
    path = tmp_path / "hyde.json"
    CachedGenerator(inner, path).generate("q")
    stored = json.loads(path.read_text(encoding="utf-8"))
    next(iter(stored.values()))["ms"] = 1234.0
    path.write_text(json.dumps(stored), encoding="utf-8")

    replay = CachedGenerator(inner, path)

    assert replay.generate("q") == "passage"
    assert inner.calls == 1
    assert replay.latency_correction_ms == pytest.approx(1234.0, abs=50)
