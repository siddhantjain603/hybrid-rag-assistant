"""Compare two retrieval strategies on the same question."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from backend.app.schemas.config import VARIANTS  # noqa: E402
from frontend.utils.loader import get_pipeline, get_store, load_secrets  # noqa: E402

st.set_page_config(page_title="Retrieval Lab", page_icon="🧪", layout="wide")
load_secrets()

st.title("Retrieval Lab")
st.write("Run one question through two strategies and compare ranking and latency.")

names = list(VARIANTS)

with st.form("lab"):
    question = st.text_input(
        "Question", max_chars=300, placeholder="What happens on a 429 response?"
    )
    left, right = st.columns(2)
    first = left.selectbox("Strategy A", names, index=names.index("bm25"))
    second = right.selectbox("Strategy B", names, index=names.index("hybrid-tinybert"))
    submitted = st.form_submit_button("Compare", type="primary")

if submitted and question.strip():
    store = get_store()

    for column, name in zip(st.columns(2), (first, second)):
        with column:
            st.subheader(name)

            if VARIANTS[name].use_hyde and not os.getenv("GROQ_API_KEY"):
                st.warning("HyDE needs GROQ_API_KEY.")
                continue

            pipeline = get_pipeline(name)

            with st.spinner("Retrieving..."):
                result = pipeline.retrieve(question)

            for hit in result.hits:
                chunk = store.get(hit.chunk_id)

                with st.expander(f"{hit.rank}. {chunk.source} ({hit.score:.4f})"):
                    st.text(chunk.contextual_text)

            st.caption(" · ".join(f"{e.stage} {e.latency_ms:.0f} ms" for e in result.trace))
