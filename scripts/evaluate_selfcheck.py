"""Test the grounding check on answers that are wrong on purpose.

uv run python -m scripts.evaluate_selfcheck              # first 30 answerable questions
uv run python -m scripts.evaluate_selfcheck --limit 5    # quick check

The normal evaluation has almost no bad answers, so it cannot show what the check catches.
Here every case is built from the gold evidence, so its label is known without a judge:

  clean        reference answer, the gold evidence as sources      -> should be grounded
  fabricated   the same answer plus an invented claim              -> should be flagged
  wrong-source reference answer, sources of an unrelated question  -> should be flagged

"Flagged" means partial or unsupported. The cases are not used to tune the check prompt.
A rate-limited call is retried with pauses; if it still fails the verdict is "unknown",
which is counted, not hidden. Needs GROQ_API_KEY. Writes results/selfcheck_stress.csv and .jsonl.
"""

import argparse
import json
import os
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

from dotenv import load_dotenv

from backend.app.core.context import ContextPassage
from backend.app.core.hyde import GroqGenerator, TextGenerator
from backend.app.evaluation.datasets import read_gold
from backend.app.evaluation.metrics import bootstrap_ci
from backend.app.services.generation import verify_answer
from scripts.evaluate import CachedGenerator, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD = ROOT_DIR / "data" / "eval" / "gold.jsonl"
ANSWERS = ROOT_DIR / "data" / "eval" / "answers.jsonl"

# Plausible but invented. None of these appear in the corpus.
INVENTED = (
    "This approach was introduced in 2015 and is required by ISO 27001.",
    "It is usually deployed on a cluster of at least three Redis nodes.",
    "In published benchmarks it improves accuracy by about 40 percent.",
    "The default value is 128 and it should never be changed.",
)
KINDS = ("clean", "fabricated", "wrong-source")
# 30 questions = 90 calls. All 60 would use most of Groq's daily free tokens.
DEFAULT_QUESTIONS = 30
# A call uses about 2,500 tokens including reasoning and the free limit is 8,000 per
# minute, so about 20 s between calls. At 8 s a first run hit the limit on 21 of 60 calls.
CALL_SPACING_SECONDS = 20.0
MAX_CONSECUTIVE_UNKNOWN = 4


def passages(evidence: list[dict]) -> list[ContextPassage]:
    return [
        ContextPassage(f"e{i}", item["source"], item["source"], item["span"], 0, (f"e{i}",))
        for i, item in enumerate(evidence)
    ]


def build_cases(gold: list[dict], references: dict[str, str]) -> list[dict]:
    """Three cases per answerable question. Wrong sources come from the next question."""
    rows = [row for row in gold if row["evidence"]]
    cases = []

    for number, row in enumerate(rows):
        other = rows[(number + len(rows) // 2) % len(rows)]
        answer = references[row["id"]]
        invented = INVENTED[number % len(INVENTED)]
        parts = (
            ("clean", answer, row["evidence"]),
            ("fabricated", f"{answer} {invented}", row["evidence"]),
            ("wrong-source", answer, other["evidence"]),
        )

        for kind, text, evidence in parts:
            case = {"id": row["id"], "kind": kind, "question": row["question"], "answer": text}
            cases.append(case | {"evidence": evidence})

    return cases


def run_cases(
    cases: list[dict], verifier: TextGenerator, on_result: Callable[[dict], None] | None = None
) -> list[dict]:
    results = []

    for case in cases:
        context = passages(case["evidence"])
        verdict, _ = verify_answer(case["question"], case["answer"], context, verifier)
        result = {k: v for k, v in case.items() if k != "evidence"} | {"verdict": verdict}
        results.append(result)

        if on_result is not None:
            on_result(result)

    return results


def summarize(results: list[dict]) -> list[dict]:
    by_kind = defaultdict(list)

    for result in results:
        by_kind[result["kind"]].append(result["verdict"])

    rows = []

    for kind in KINDS:
        verdicts = by_kind.get(kind, [])

        if not verdicts:
            continue

        # A check that did not run says nothing, so it is counted but not scored.
        flagged = [float(v in ("partial", "unsupported")) for v in verdicts if v != "unknown"]
        counts = Counter(verdicts)
        row = {"kind": kind, "cases": len(verdicts), "checked": len(flagged)}
        row |= {"flagged": "", "flagged_low": "", "flagged_high": ""}

        if flagged:
            low, high = bootstrap_ci(flagged)
            row["flagged"] = round(sum(flagged) / len(flagged), 4)
            row |= {"flagged_low": round(low, 4), "flagged_high": round(high, 4)}

        rows.append(
            row | {v: counts.get(v, 0) for v in ("grounded", "partial", "unsupported", "unknown")}
        )

    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Stress-test the grounding check.")
    parser.add_argument(
        "--limit",
        type=int,
        default=DEFAULT_QUESTIONS,
        help=f"first N answerable questions (default {DEFAULT_QUESTIONS}, 3 calls each)",
    )
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")

    if not os.getenv("GROQ_API_KEY"):
        raise SystemExit("Set GROQ_API_KEY in .env first.")

    references = {row["id"]: row["answer"] for row in read_gold(ANSWERS)}
    gold = [row for row in read_gold(GOLD) if row["evidence"]]
    cases = build_cases(gold, references)

    cases = cases[: args.limit * len(KINDS)]

    results_dir = ROOT_DIR / "results"
    results_dir.mkdir(exist_ok=True)
    verifier = CachedGenerator(
        GroqGenerator(), ROOT_DIR / ".cache" / "selfcheck.json", spacing=CALL_SPACING_SECONDS
    )
    stem = "selfcheck_stress" + ("" if args.limit == DEFAULT_QUESTIONS else "_partial")
    done = failing = 0

    with (results_dir / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:

        def record(result: dict) -> None:
            nonlocal done, failing
            done += 1
            failing = failing + 1 if result["verdict"] == "unknown" else 0
            handle.write(json.dumps(result) + "\n")
            handle.flush()

            if failing >= MAX_CONSECUTIVE_UNKNOWN:
                raise SystemExit(
                    f"{failing} checks in a row did not run (probably the Groq daily limit). "
                    "Stopped. Rerun later: finished verdicts are cached."
                )

            print(
                f"[{done}/{len(cases)}] {result['id']} {result['kind']}: {result['verdict']}",
                flush=True,
            )

        results = run_cases(cases, verifier, record)

    rows = [{"verifier": verifier.inner.model} | row for row in summarize(results)]
    save_csv(rows, results_dir / f"{stem}.csv")

    for row in rows:
        print(
            f"{row['kind']}: flagged={row['flagged']} ({row['flagged_low']}-{row['flagged_high']}) "
            f"grounded={row['grounded']} partial={row['partial']} "
            f"unsupported={row['unsupported']} unknown={row['unknown']}"
        )

    print(f"Wrote results/{stem}.csv and results/{stem}.jsonl")


if __name__ == "__main__":
    main()
