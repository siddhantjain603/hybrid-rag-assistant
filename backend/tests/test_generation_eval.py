import json
from pathlib import Path

from backend.app.evaluation.datasets import read_gold
from backend.app.evaluation.judge import GeminiJudge, judge_answer, parse_judgement
from backend.app.services.generation import ABSTAIN_ANSWER
from backend.tests.test_pipeline import FakeGenerator, make_pipeline
from scripts.evaluate_generation import check_report, run_question, summarize

EVAL_DIR = Path(__file__).resolve().parents[2] / "data" / "eval"
GOOD = json.dumps({"faithful": True, "correct": True, "reason": "ok"})


def make_record(answerable=True, abstained=False, verdict="grounded", correct=True, faithful=True):
    record = {"id": "x", "answerable": answerable, "failed": False, "abstained": abstained}

    if not abstained:
        record |= {"verdict": verdict, "verify_ms": 100.0}

        if answerable:
            record["judge"] = {"faithful": faithful, "correct": correct, "reason": ""}

    return record


def test_every_answerable_question_has_one_reference_answer():
    gold = read_gold(EVAL_DIR / "gold.jsonl")
    references = read_gold(EVAL_DIR / "answers.jsonl")

    assert sorted(r["id"] for r in references) == sorted(r["id"] for r in gold if r["evidence"])
    assert all(r["answer"].strip() for r in references)


def test_judgement_is_read_from_a_fenced_reply():
    assert parse_judgement(f"```json\n{GOOD}\n```")["correct"] is True


def test_unusable_judge_replies_are_rejected():
    for reply in ("yes", "{broken", '{"faithful": "yes", "correct": true}', '{"correct": true}'):
        assert parse_judgement(reply) is None


def test_judge_failure_is_unjudged_not_a_score():
    errors = []
    judge = FakeGenerator(error=TimeoutError())

    assert judge_answer("q", "r", "a", [], judge, on_error=errors.append) is None
    assert len(errors) == 1


def test_judge_uses_one_fixed_gemini_model(monkeypatch):
    monkeypatch.delenv("GEMINI_JUDGE_MODEL", raising=False)

    assert GeminiJudge("some-model").models == ["gemini/some-model"]
    assert len(GeminiJudge().models) == 1


def test_run_question_records_answer_verdict_and_judgement():
    row = {"id": "q1", "question": "q", "evidence": [{"source": "none.md", "span": "x"}]}
    llm = FakeGenerator("GROUNDED")
    record = run_question(row, "ref", make_pipeline("bm25"), llm, FakeGenerator(GOOD))

    assert not record["failed"]
    assert record["verdict"] == "grounded"
    assert record["judge"]["correct"]
    assert record["evidence_retrieved"] == 0


def test_abstention_needs_no_check_and_no_judge():
    row = {"id": "u1", "question": "q", "evidence": []}
    judge = FakeGenerator(GOOD)
    llm = FakeGenerator(ABSTAIN_ANSWER)
    record = run_question(row, "", make_pipeline("bm25"), llm, judge)

    assert record["abstained"]
    assert llm.calls == 1
    assert judge.calls == 0


def test_arms_differ_only_where_the_check_withholds_an_answer():
    records = [
        make_record(),
        make_record(verdict="unsupported", correct=False, faithful=False),
        make_record(answerable=False, verdict="unsupported"),
        make_record(answerable=False, abstained=True),
    ]
    plain, checked = summarize(records)

    assert (plain["correct"], checked["correct"]) == (0.5, 0.5)
    assert (plain["faithful"], checked["faithful"]) == (0.5, 1.0)
    assert (plain["false_abstention"], checked["false_abstention"]) == (0.0, 0.5)
    assert plain["unanswerable_abstention"] == 0.5
    assert checked["unanswerable_abstention"] == 1.0


def test_failed_and_unjudged_questions_are_counted_not_scored():
    unjudged = make_record() | {"judge": None}
    failed = {"id": "f", "answerable": True, "failed": True}
    plain, _ = summarize([make_record(), unjudged, failed])

    assert (plain["failed"], plain["unjudged"], plain["correct"]) == (1, 1, 1.0)


def test_check_report_compares_verdicts_with_the_judge():
    records = [
        make_record(verdict="partial", faithful=False),
        make_record(verdict="grounded", faithful=False),
        make_record(),
    ]
    report = check_report(records)

    assert report["unfaithful_flagged"] == "1/2"
    assert report["faithful_flagged"] == "0/1"
