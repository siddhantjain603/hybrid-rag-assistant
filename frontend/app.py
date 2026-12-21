"""Ask a question and get a cited answer."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import streamlit as st  # noqa: E402

from frontend.utils import theme  # noqa: E402

# Protects the free Groq quota on the public app.
MAX_QUESTIONS = 20

st.set_page_config(page_title="Hybrid RAG Assistant", page_icon="🔎")
theme.apply_theme()

# The model libraries take a while to import, so say so instead of showing a blank page.
with st.container(key="startup"), st.spinner("Starting up. The first load can take a minute..."):
    from backend.app.core.llm import FallbackGenerator, fallback_chain
    from backend.app.core.semantic_cache import SemanticCache
    from backend.app.schemas.config import VARIANTS
    from backend.app.services.generation import answer_question
    from frontend.utils.loader import (
        get_encoder,
        get_pipeline,
        get_store,
        load_secrets,
        warm_llm,
    )

    store = get_store()

load_secrets()
theme.sidebar_brand_and_nav("ask")

names = list(VARIANTS)

theme.sidebar_section("Controls")

with st.sidebar:
    variant = st.selectbox("Retrieval strategy", names, index=names.index("hybrid-tinybert"))
    use_cache = st.toggle("Semantic cache", value=True)
    self_check = st.toggle(
        "Grounding check",
        value=False,
        help="A second LLM call checks that the sources support the answer. Slower.",
    )

theme.sidebar_status(len(store.chunks))
theme.topbar(f"strategy: {variant}")
theme.hero(
    "Grounded answers",
    "Ask the docs.",
    "See the sources.",
    "Ask about chunking, BM25, embeddings, fusion, reranking or evaluation. "
    "Answers come only from this project's documents.",
    [
        ("Strategies", str(len(VARIANTS)), "variants"),
        ("Corpus", str(len(store.chunks)), "chunks"),
        ("Fusion", "RRF", "k=60"),
        ("Cache", "0.25", "cosine"),
    ],
)

if not fallback_chain():
    st.warning("No LLM API key is set, so answers are off. Retrieval Lab still works.")
    st.stop()

# Load the models before the first question, not during it.
get_pipeline(variant)
warm_llm()

# One cache per variant and per visitor.
caches = st.session_state.setdefault("caches", {})
used = st.session_state.setdefault("questions_asked", 0)

theme.section("01", "Ask a question")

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
        key = (variant, self_check)
        cache = caches.setdefault(key, SemanticCache(get_encoder()))

    pipeline = get_pipeline(variant)

    with st.spinner("Searching and writing the answer..."):
        verifier = FallbackGenerator() if self_check else None
        answer = answer_question(question, pipeline, FallbackGenerator(), cache, verifier)

    if not answer.cached:
        st.session_state.questions_asked += 1

    model = next((e.detail.get("model") for e in answer.trace if e.stage == "generate"), None)
    source = "cache" if answer.cached else model or "the LLM"
    theme.section("02", "Answer", f"from {source}")
    theme.pipeline_trace(answer.trace)

    if answer.failed:
        st.error(answer.text)
    else:
        with st.container(key="answer-cached" if answer.cached else "answer"):
            if answer.cached:
                st.caption("Served from the semantic cache, no LLM call.")

            st.markdown(answer.text)

    if answer.grounding == "grounded":
        st.success("Grounding check: the sources support this answer.")
    elif answer.grounding == "partial":
        st.warning("Grounding check: some claims are not supported. Read the sources.")
    elif answer.grounding == "unsupported":
        st.info("Grounding check: the draft was not supported by the sources, so it was withheld.")
    elif answer.grounding == "unknown":
        st.warning("Grounding check could not run, so this answer is unchecked.")

    if answer.citations:
        theme.section("03", "Sources", f"{len(answer.citations)} cited")

        for number, passage in answer.citations.items():
            with st.expander(f"Source {number}: {passage.source}"):
                st.text(passage.text)
else:
    theme.section("02", "How it works")
    theme.steps(
        [
            ("STEP 1", "Retrieve", "BM25 matches exact terms while embeddings match meaning."),
            ("STEP 2", "Fuse and rerank", "RRF merges both lists and a cross-encoder reorders."),
            ("STEP 3", "Answer", "Groq writes a cited answer, or says it is not in the documents."),
        ]
    )

theme.footer()
