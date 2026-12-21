"""Evaluation results, read from the CSV files in results/."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from frontend.utils import theme  # noqa: E402
from frontend.utils.results import (  # noqa: E402
    CORPUS_LABELS,
    mrr_by_variant,
    read_rows,
    retrieval_table,
)

st.set_page_config(page_title="Results", page_icon="📊", layout="wide")

theme.apply_theme()
theme.sidebar_brand_and_nav("results")
theme.topbar("evaluation")
theme.hero(
    "Results",
    "Measured,",
    "not claimed.",
    "Test split, run once after the question set was frozen. Intervals are 95% bootstrap.",
)

theme.section("1", "Retrieval", "Recall, MRR and nDCG at 5")
rows = read_rows("ablation_test.csv")

if not rows:
    st.info("No retrieval results found in results/.")

for corpus in dict.fromkeys(row["corpus"] for row in rows):
    st.subheader(CORPUS_LABELS.get(corpus, corpus))
    table = retrieval_table(rows, corpus)
    st.dataframe(table, hide_index=True, width="stretch")
    st.caption("MRR@5 by variant")
    st.bar_chart(mrr_by_variant(rows, corpus), horizontal=True, color="#C6F135")

st.caption(
    "The custom corpus has 30 test questions, so intervals are wide and small gaps are not "
    "reliable. Latency is retrieval p50 on a CPU runner. The best variant differs by corpus."
)

generation = read_rows("generation_test.csv")

if generation:
    theme.section("2", "Answers", "Judged by Gemini against reference answers")
    st.dataframe(
        [
            {
                "Arm": row["arm"],
                "Correct": f"{float(row['correct']):.2f}" if row["correct"] else "-",
                "Faithful": f"{float(row['faithful']):.2f}" if row["faithful"] else "-",
                "False abstention": row["false_abstention"] or "-",
                "Unanswerable abstained": row["unanswerable_abstention"] or "-",
                "Failed": row["failed"],
                "Unjudged": row["unjudged"],
            }
            for row in generation
        ],
        hide_index=True,
        width="stretch",
    )

stress = read_rows("selfcheck_stress.csv")

if stress:
    theme.section("3", "Grounding check", "Stress test on answers that are wrong on purpose")
    st.dataframe(
        [
            {
                "Case": row["kind"],
                "Should be flagged": "no" if row["kind"] == "clean" else "yes",
                "Checked": row["checked"],
                "Flagged": row["flagged"] or "-",
                "Did not run": row["unknown"],
            }
            for row in stress
        ],
        hide_index=True,
        width="stretch",
    )

theme.footer()
