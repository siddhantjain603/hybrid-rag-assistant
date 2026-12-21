from frontend.utils.results import (
    RESULTS_DIR,
    interval,
    mrr_by_variant,
    read_rows,
    retrieval_table,
)

ROW = {
    "corpus": "custom",
    "variant": "bm25",
    "failed": "0",
    "hyde_fallbacks": "2",
    "recall@5": "0.7333",
    "recall@5_low": "0.5667",
    "recall@5_high": "0.9",
    "mrr@5": "0.6633",
    "mrr@5_low": "0.4967",
    "mrr@5_high": "0.82",
    "ndcg@5": "0.6802",
    "ndcg@5_low": "0.5129",
    "ndcg@5_high": "0.8339",
    "p50_ms": "0.3",
}


def test_interval_is_formatted_and_missing_values_are_a_dash():
    assert interval(ROW, "recall@5") == "0.73 (0.57-0.90)"
    assert interval({}, "recall@5") == "-"
    assert interval(ROW | {"recall@5": ""}, "recall@5") == "-"


def test_table_has_one_row_per_variant_and_counts_fallbacks_as_failures():
    rows = [ROW, ROW | {"corpus": "scifact"}]
    table = retrieval_table(rows, "custom")

    assert len(table) == 1
    assert table[0]["Failed"] == 2
    assert mrr_by_variant(rows, "scifact") == {"bm25": 0.6633}


def test_missing_file_gives_no_rows():
    assert read_rows("does-not-exist.csv") == []


def test_committed_ablation_results_can_be_shown():
    rows = read_rows("ablation_test.csv")

    assert rows, f"expected {RESULTS_DIR / 'ablation_test.csv'}"
    assert len(retrieval_table(rows, "custom")) == 8
