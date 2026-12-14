"""LLM calls through LiteLLM, moving to the next model when one fails.

Used by the app. Evaluation keeps one fixed model so its numbers stay comparable.
"""

from __future__ import annotations

import logging
import os
from collections.abc import Callable

from backend.app.core.hyde import DEFAULT_GROQ_MODEL

# Keeps LiteLLM from downloading its price list at import time.
os.environ.setdefault("LITELLM_LOCAL_MODEL_COST_MAP", "True")

DEFAULT_GROQ_FALLBACK = "openai/gpt-oss-20b"
DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"

logger = logging.getLogger(__name__)


def fallback_chain() -> list[str]:
    """Models to try in order, skipping providers that have no API key."""
    models = []

    if os.getenv("GROQ_API_KEY"):
        primary = os.getenv("GROQ_MODEL") or DEFAULT_GROQ_MODEL
        backup = os.getenv("GROQ_FALLBACK_MODEL") or DEFAULT_GROQ_FALLBACK
        models += [f"groq/{name}" for name in dict.fromkeys([primary, backup])]

    if os.getenv("GEMINI_API_KEY"):
        models.append(f"gemini/{os.getenv('GEMINI_MODEL') or DEFAULT_GEMINI_MODEL}")

    return models


def _complete(**kwargs):
    from litellm import completion

    return completion(**kwargs)


class FallbackGenerator:
    """A TextGenerator that tries each model once, until one returns text."""

    def __init__(
        self,
        models: list[str] | None = None,
        timeout: float = 20.0,
        complete: Callable = _complete,
    ) -> None:
        self.models = fallback_chain() if models is None else models
        self.timeout = timeout
        self.complete = complete
        self.last_model: str | None = None

    def generate(self, prompt: str) -> str:
        if not self.models:
            raise ValueError("No LLM API key is set")

        self.last_model = None
        last_error: Exception | None = None

        for model in self.models:
            options = {}

            # gpt-oss spends completion tokens on reasoning, which can empty the reply.
            if "gpt-oss" in model:
                options["reasoning_effort"] = "low"

            try:
                response = self.complete(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=0,
                    max_tokens=1024,
                    timeout=self.timeout,
                    num_retries=0,
                    drop_params=True,
                    **options,
                )
            except Exception as error:  # rate limit, outage, bad model: try the next one
                logger.warning("%s failed: %s", model, type(error).__name__)
                last_error = error
                continue

            text = response.choices[0].message.content or ""

            if text.strip():
                self.last_model = model
                return text

            logger.warning("%s returned an empty reply", model)

        if last_error is not None:
            raise last_error

        return ""
