"""HTTP API: the same retrieval and answer code as the Streamlit app.

uv run uvicorn backend.app.api.main:app
"""

from collections.abc import Callable
from functools import lru_cache
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from backend.app.core.hyde import TextGenerator
from backend.app.core.llm import FallbackGenerator, fallback_chain
from backend.app.core.store import build_store
from backend.app.schemas.config import VARIANTS
from backend.app.services.generation import answer_question
from backend.app.services.pipeline import RetrievalPipeline, build_pipeline

ROOT_DIR = Path(__file__).resolve().parents[3]
DEFAULT_VARIANT = "hybrid-tinybert"
VariantName = Literal[tuple(VARIANTS)]  # type: ignore[valid-type]


class AskRequest(BaseModel):
    question: str = Field(min_length=1, max_length=300)
    variant: VariantName = DEFAULT_VARIANT
    grounding_check: bool = False


class Citation(BaseModel):
    number: int
    source: str
    text: str


class TraceItem(BaseModel):
    stage: str
    status: str
    latency_ms: float
    detail: dict


class AskResponse(BaseModel):
    answer: str
    abstained: bool
    grounding: str
    model: str | None
    citations: list[Citation]
    trace: list[TraceItem]


def create_app(
    get_pipeline: Callable[[str], RetrievalPipeline],
    make_llm: Callable[[], TextGenerator],
    llm_ready: Callable[[], bool],
) -> FastAPI:
    """Wire the routes to the models. Tests pass fakes, so no model is downloaded."""
    app = FastAPI(title="Hybrid RAG Assistant", version="0.1.0")

    @app.get("/health")
    def health() -> dict:
        """Liveness only: the process is up. It does not load models or call an LLM."""
        return {"status": "ok"}

    @app.get("/variants")
    def variants() -> dict:
        return {"default": DEFAULT_VARIANT, "variants": list(VARIANTS)}

    @app.post("/ask", response_model=AskResponse)
    def ask(request: AskRequest) -> AskResponse:
        if not llm_ready():
            raise HTTPException(503, "No LLM API key is set on the server")

        llm = make_llm()
        verifier = make_llm() if request.grounding_check else None
        answer = answer_question(
            request.question, get_pipeline(request.variant), llm, verifier=verifier
        )

        if answer.failed:
            raise HTTPException(502, answer.text)

        generate = next((event for event in answer.trace if event.stage == "generate"), None)

        return AskResponse(
            answer=answer.text,
            abstained=answer.abstained,
            grounding=answer.grounding,
            model=generate.detail.get("model") if generate else None,
            citations=[
                Citation(number=number, source=passage.source, text=passage.text)
                for number, passage in answer.citations.items()
            ],
            trace=[
                TraceItem(
                    stage=event.stage,
                    status=event.status,
                    latency_ms=round(event.latency_ms, 1),
                    detail=event.detail,
                )
                for event in answer.trace
            ],
        )

    return app


def create_default_app() -> FastAPI:
    load_dotenv(ROOT_DIR / ".env")

    @lru_cache(maxsize=1)
    def store():
        return build_store(ROOT_DIR / "data" / "docs")

    @lru_cache(maxsize=len(VARIANTS))
    def pipeline(name: str) -> RetrievalPipeline:
        return build_pipeline(store(), VARIANTS[name], cache_dir=ROOT_DIR / ".cache")

    return create_app(pipeline, FallbackGenerator, lambda: bool(fallback_chain()))


app = create_default_app()
