from backend.app.core.semantic_cache import SemanticCache
from backend.app.services.generation import ABSTAIN_ANSWER, answer_question, build_prompt
from backend.tests.fakes import FakeEncoder
from backend.tests.test_pipeline import FakeGenerator, make_pipeline


def test_prompt_numbers_the_sources():
    context = make_pipeline("bm25").retrieve("q").context
    prompt = build_prompt("q", context)

    assert "[Source 1]" in prompt
    assert f"[Source {len(context)}]" in prompt
    assert context[0].text in prompt


def test_citations_map_to_passages_and_ignore_invalid_numbers():
    pipeline = make_pipeline("bm25")
    context = pipeline.retrieve("q").context
    answer = answer_question("q", pipeline, FakeGenerator("Yes [Source 2] and [Source 99]."))

    assert answer.citations == {2: context[1]}


def test_abstention_is_flagged_and_not_cached():
    cache = SemanticCache(FakeEncoder())
    answer = answer_question("q", make_pipeline("bm25"), FakeGenerator(ABSTAIN_ANSWER), cache)

    assert answer.abstained
    assert not answer.citations
    assert len(cache) == 0


def test_llm_failure_is_reported_and_not_cached():
    cache = SemanticCache(FakeEncoder())
    llm = FakeGenerator(error=TimeoutError())
    answer = answer_question("q", make_pipeline("bm25"), llm, cache)

    assert answer.failed
    assert "TimeoutError" in answer.text
    assert len(cache) == 0


def test_repeat_question_is_served_from_the_cache():
    cache = SemanticCache(FakeEncoder())
    pipeline = make_pipeline("bm25")
    llm = FakeGenerator("Answer [Source 1].")

    first = answer_question("what is rank fusion", pipeline, llm, cache)
    second = answer_question("what is rank fusion", pipeline, llm, cache)

    assert llm.calls == 1
    assert second.cached and not first.cached
    assert second.text == first.text
    assert [event.stage for event in second.trace] == ["cache"]


def test_unrelated_question_misses_the_cache():
    cache = SemanticCache(FakeEncoder())
    cache.store("what is rank fusion", "value")

    value, distance = cache.lookup("streamlit page layout")

    assert value is None
    assert distance > cache.threshold
