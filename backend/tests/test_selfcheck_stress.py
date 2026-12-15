from backend.tests.test_pipeline import FakeGenerator
from scripts.evaluate_selfcheck import INVENTED, KINDS, build_cases, run_cases, summarize

GOLD = [
    {
        "id": f"q{i}",
        "question": f"question {i}",
        "evidence": [{"source": f"{i}.md", "span": f"s{i}"}],
    }
    for i in range(4)
] + [{"id": "u1", "question": "unanswerable", "evidence": []}]
REFERENCES = {f"q{i}": f"answer {i}" for i in range(4)}


def test_three_cases_per_answerable_question_and_none_for_unanswerable():
    cases = build_cases(GOLD, REFERENCES)

    assert len(cases) == 12
    assert {c["id"] for c in cases} == set(REFERENCES)
    assert [c["kind"] for c in cases[:3]] == list(KINDS)


def test_fabricated_adds_an_invented_claim_and_keeps_the_evidence():
    clean, fabricated, _ = build_cases(GOLD, REFERENCES)[:3]

    assert fabricated["answer"].startswith(clean["answer"])
    assert fabricated["answer"].removeprefix(clean["answer"] + " ") in INVENTED
    assert fabricated["evidence"] == clean["evidence"]


def test_wrong_source_case_uses_another_questions_evidence():
    for case in build_cases(GOLD, REFERENCES):
        if case["kind"] == "wrong-source":
            own = next(r for r in GOLD if r["id"] == case["id"])
            assert case["evidence"] != own["evidence"]


def test_summary_counts_flagged_verdicts_per_kind():
    results = run_cases(build_cases(GOLD, REFERENCES), FakeGenerator("PARTIAL"))
    rows = {row["kind"]: row for row in summarize(results)}

    assert set(rows) == set(KINDS)
    assert rows["clean"]["flagged"] == 1.0 and rows["clean"]["partial"] == 4


def test_progress_callback_gets_every_result():
    seen = []
    results = run_cases(build_cases(GOLD, REFERENCES), FakeGenerator("GROUNDED"), seen.append)

    assert seen == results and len(seen) == 12
