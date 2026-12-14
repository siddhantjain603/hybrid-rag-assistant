"""HyDE: search with a hypothetical answer passage, falling back to the question."""

from __future__ import annotations

import os
from time import perf_counter
from typing import Protocol

from backend.app.core.interfaces import TraceEvent, validate_query

DEFAULT_GROQ_MODEL = "openai/gpt-oss-120b"

HYDE_PROMPT = (
    "Write a short factual passage of about 60 words that could appear in technical "
    "documentation about retrieval-augmented generation and LLM applications, and answers "
    "the question below. Read abbreviations in that context. Return only the passage.\n\n"
    "Question: {question}"
)


class TextGenerator(Protocol):
    def generate(self, prompt: str) -> str: ...


class GroqGenerator:
    """Lazy Groq client. Reads GROQ_API_KEY and GROQ_MODEL from the environment."""

    def __init__(self, model: str | None = None, timeout: float = 20.0) -> None:
        self.model = model or os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        self.timeout = timeout
        # gpt-oss spends completion tokens on reasoning, which can leave the reply empty.
        is_reasoning = self.model.startswith("openai/gpt-oss")
        self.options = {"reasoning_effort": "low"} if is_reasoning else {}
        self._client = None

    def generate(self, prompt: str) -> str:
        if self._client is None:
            from groq import Groq

            # No automatic retries: HyDE makes exactly one LLM call per query.
            self._client = Groq(timeout=self.timeout, max_retries=0)

        response = self._client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0,
            max_completion_tokens=1024,
            **self.options,
        )

        return response.choices[0].message.content or ""


def hypothetical_passage(
    question: str, generator: TextGenerator, prompt: str = HYDE_PROMPT
) -> tuple[str, TraceEvent]:
    """Return the text to embed, plus a trace event.

    On any failure or empty reply, the original question is returned.
    """
    question = validate_query(question)
    start = perf_counter()

    try:
        passage = generator.generate(prompt.format(question=question)).strip()
        reason = "" if passage else "empty response"
    except Exception as error:  # any provider failure must not break retrieval
        passage = ""
        reason = type(error).__name__

    elapsed_ms = (perf_counter() - start) * 1000

    if passage:
        return passage, TraceEvent("hyde", "ok", elapsed_ms, {"llm_calls": 1})

    return question, TraceEvent(
        "hyde", "error", elapsed_ms, {"llm_calls": 1, "reason": reason, "fallback": True}
    )
