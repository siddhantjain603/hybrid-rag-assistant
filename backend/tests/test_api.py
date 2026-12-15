from fastapi.testclient import TestClient

from backend.app.api.main import create_app
from backend.app.services.generation import ABSTAIN_ANSWER
from backend.tests.test_pipeline import FakeGenerator, make_pipeline


class Verifying(FakeGenerator):
    """Answers questions with the reply and grounding checks with the verdict."""

    def __init__(self, reply, error, verdict):
        super().__init__(reply, error)
        self.verdict = verdict

    def generate(self, prompt):
        if prompt.startswith("Check whether"):
            return self.verdict

        return super().generate(prompt)


def make_client(reply="Answer [Source 1].", ready=True, error=None, verdict="GROUNDED"):
    app = create_app(
        lambda name: make_pipeline("bm25"),
        lambda: Verifying(reply, error, verdict),
        lambda: ready,
    )
    return TestClient(app)


def test_health_needs_no_models():
    response = make_client().get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_variants_lists_all_eight():
    body = make_client().get("/variants").json()

    assert len(body["variants"]) == 8
    assert body["default"] in body["variants"]


def test_ask_returns_answer_citations_and_trace():
    body = make_client().post("/ask", json={"question": "what is rrf"}).json()

    assert body["answer"] == "Answer [Source 1]."
    assert body["citations"][0]["number"] == 1
    assert body["trace"][-1]["stage"] == "generate"
    assert body["grounding"] == ""


def test_grounding_check_is_optional_and_reported():
    body = make_client().post("/ask", json={"question": "q", "grounding_check": True}).json()

    assert body["grounding"] == "grounded"
    assert body["trace"][-1]["stage"] == "verify"


def test_abstention_is_reported():
    body = make_client(reply=ABSTAIN_ANSWER).post("/ask", json={"question": "q"}).json()

    assert body["abstained"] and body["citations"] == []


def test_invalid_requests_are_rejected():
    client = make_client()

    assert client.post("/ask", json={"question": ""}).status_code == 422
    assert client.post("/ask", json={"question": "x" * 301}).status_code == 422
    assert client.post("/ask", json={"question": "q", "variant": "nope"}).status_code == 422


def test_missing_key_is_503_and_llm_failure_is_502():
    assert make_client(ready=False).post("/ask", json={"question": "q"}).status_code == 503
    assert make_client(error=TimeoutError()).post("/ask", json={"question": "q"}).status_code == 502
