from types import SimpleNamespace

import pytest

from backend.app.core.llm import FallbackGenerator, fallback_chain


def reply(text):
    return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=text))])


def fake_completion(outcomes, calls):
    def complete(**kwargs):
        calls.append(kwargs)
        outcome = outcomes[kwargs["model"]]

        if isinstance(outcome, Exception):
            raise outcome

        return reply(outcome)

    return complete


def test_moves_on_after_an_error_or_an_empty_reply():
    calls = []
    outcomes = {"groq/openai/gpt-oss-120b": TimeoutError(), "b": "", "gemini/x": "answer"}
    generator = FallbackGenerator(list(outcomes), complete=fake_completion(outcomes, calls))

    assert generator.generate("q") == "answer"
    assert generator.last_model == "gemini/x"
    assert [call["model"] for call in calls] == list(outcomes)
    assert calls[0]["reasoning_effort"] == "low"
    assert "reasoning_effort" not in calls[2]


def test_first_working_model_stops_the_chain():
    calls = []
    outcomes = {"a": "answer", "b": "unused"}
    generator = FallbackGenerator(list(outcomes), complete=fake_completion(outcomes, calls))

    assert generator.generate("q") == "answer"
    assert len(calls) == 1


def test_raises_the_last_error_when_every_model_fails():
    outcomes = {"a": TimeoutError(), "b": ConnectionError()}
    generator = FallbackGenerator(list(outcomes), complete=fake_completion(outcomes, []))

    with pytest.raises(ConnectionError):
        generator.generate("q")


def test_chain_skips_providers_without_a_key(monkeypatch):
    for name in ("GROQ_API_KEY", "GEMINI_API_KEY", "GROQ_MODEL", "GEMINI_MODEL"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("GROQ_FALLBACK_MODEL", raising=False)

    assert fallback_chain() == []

    monkeypatch.setenv("GROQ_API_KEY", "x")
    assert fallback_chain() == ["groq/openai/gpt-oss-120b", "groq/openai/gpt-oss-20b"]

    monkeypatch.setenv("GEMINI_API_KEY", "y")
    assert fallback_chain()[-1].startswith("gemini/")
