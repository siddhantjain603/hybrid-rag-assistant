"""Ask a question and get a cited answer."""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from backend.app.core.hyde import GroqGenerator  # noqa: E402
from backend.app.core.semantic_cache import SemanticCache  # noqa: E402
from backend.app.schemas.config import VARIANTS  # noqa: E402
from backend.app.services.generation import answer_question  # noqa: E402
from frontend.utils.loader import get_encoder, get_pipeline, load_secrets  # noqa: E402

# Protects the free Groq quota on the public app.
MAX_QUESTIONS = 20

st.set_page_config(page_title="Hybrid RAG Assistant", page_icon="🔎")
load_secrets()

st.title("Hybrid RAG Assistant")
st.write(
    "Ask about RAG: chunking, BM25, embeddings, fusion, reranking, evaluation. "
    "Answers come only from this project's documents, with sources."
)

names = list(VARIANTS)

with st.sidebar:
    variant = st.selectbox("Retrieval strategy", names, index=names.index("hybrid-tinybert"))
    use_cache = st.toggle("Semantic cache", value=True)

if not os.getenv("GROQ_API_KEY"):
    st.warning("GROQ_API_KEY is not set, so answers are off. Retrieval Lab still works.")
    st.stop()

# One cache per variant and per visitor.
caches = st.session_state.setdefault("caches", {})
used = st.session_state.setdefault("questions_asked", 0)

with st.form("ask"):
    question = st.text_input(
        "Your question", max_chars=300, placeholder="How does reciprocal rank fusion work?"
    )
    submitted = st.form_submit_button("Ask", type="primary")

if submitted and question.strip():
    if used >= MAX_QUESTIONS:
        st.error("Question limit reached for this session.")
        st.stop()

    cache = None

    if use_cache:
        cache = caches.setdefault(variant, SemanticCache(get_encoder()))

    pipeline = get_pipeline(variant)

    with st.spinner("Searching and writing the answer..."):
        answer = answer_question(question, pipeline, GroqGenerator(), cache)

    if not answer.cached:
        st.session_state.questions_asked += 1

    if answer.failed:
        st.error(answer.text)
    else:
        if answer.cached:
            st.success("Served from the semantic cache, no LLM call.")

        st.markdown(answer.text)

    if answer.citations:
        st.subheader("Sources")

        for number, passage in answer.citations.items():
            with st.expander(f"Source {number}: {passage.source}"):
                st.text(passage.text)

    with st.expander("Stage latency"):
        st.table(
            [
                {"stage": e.stage, "status": e.status, "ms": round(e.latency_ms, 1)}
                for e in answer.trace
            ]
        )
