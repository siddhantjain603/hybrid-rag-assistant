"""Shared, cached resources for the Streamlit pages."""

import os
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

from backend.app.core.bm25 import BM25Retriever
from backend.app.core.dense import DenseRetriever, SentenceTransformerEncoder
from backend.app.core.llm import FallbackGenerator
from backend.app.core.rerank import FlashRankReranker
from backend.app.core.store import build_store
from backend.app.schemas.config import MINILM_EMBEDDING, VARIANTS
from backend.app.services.pipeline import RetrievalPipeline

ROOT_DIR = Path(__file__).resolve().parents[2]
CACHE_DIR = ROOT_DIR / ".cache"


def load_secrets() -> None:
    """Read .env locally and Streamlit secrets when deployed."""
    load_dotenv(ROOT_DIR / ".env")

    try:
        for key in (
            "GROQ_API_KEY",
            "GROQ_MODEL",
            "GROQ_FALLBACK_MODEL",
            "GEMINI_API_KEY",
            "GEMINI_MODEL",
        ):
            if key in st.secrets:
                os.environ[key] = str(st.secrets[key])
    except FileNotFoundError:
        pass  # no secrets.toml on a local run


@st.cache_resource(show_spinner="Reading documents...")
def get_store():
    return build_store(ROOT_DIR / "data" / "docs")


@st.cache_resource
def get_encoder(model_name: str = MINILM_EMBEDDING):
    return SentenceTransformerEncoder(model_name)


@st.cache_resource(show_spinner="Loading models (slow on the first run)...")
def get_pipeline(name: str) -> RetrievalPipeline:
    config = VARIANTS[name]
    store = get_store()
    bm25 = dense = reranker = None

    if config.retrieval != "dense":
        bm25 = BM25Retriever(store)

    if config.retrieval != "bm25":
        dense = DenseRetriever(
            store,
            model_name=config.embedding_model,
            encoder=get_encoder(config.embedding_model),
            cache_dir=CACHE_DIR / "embeddings",
            query_prefix=config.query_prefix,
        )

    if config.reranker:
        reranker = FlashRankReranker(config.reranker, cache_dir=CACHE_DIR / "flashrank")

    generator = FallbackGenerator() if config.use_hyde else None

    # Models load on first use, so use them once now. HyDE is left out: no LLM call.
    if dense is not None:
        dense.retrieve("warm up", 1)

    if reranker is not None:
        reranker.score("warm up", ["warm up"])

    return RetrievalPipeline(store, config, bm25, dense, reranker, generator)


@st.cache_resource(show_spinner="Loading the LLM client...")
def warm_llm() -> None:
    """Import LiteLLM ahead of the first question. The import alone takes seconds."""
    import litellm  # noqa: F401
