"""Judge the generated answers, with and without the grounding self-check.

uv run python -m scripts.evaluate_generation                 # dev split
uv run python -m scripts.evaluate_generation --limit 3       # quick check
uv run python -m scripts.evaluate_generation --split test    # final run only

Needs GROQ_API_KEY (writes and checks answers) and GEMINI_API_KEY (judges them).
Each answer is generated once and both arms are derived from it, so the only difference
between the arms is the self-check. Replies are cached, so a rerun resumes.
Writes results/generation_<split>.csv and .jsonl (one line per question, to read).
"""

import argparse
import hashlib
import json
import os
from collections import Counter
from collections.abc import Callable
from pathlib import Path

import numpy as np
from dotenv import load_dotenv

from backend.app.core.hyde import GroqGenerator, TextGenerator
from backend.app.core.store import build_store
from backend.app.evaluation.datasets import evidence_matcher, read_gold
from backend.app.evaluation.judge import GeminiJudge, judge_answer
from backend.app.evaluation.metrics import bootstrap_ci
from backend.app.schemas.config import VARIANTS
from backend.app.services.generation import build_prompt, is_abstention, verify_answer
from backend.app.services.pipeline import RetrievalPipeline, build_pipeline
from scripts.evaluate import CachedGenerator, save_csv

ROOT_DIR = Path(__file__).resolve().parents[1]
GOLD = ROOT_DIR / "data" / "eval" / "gold.jsonl"
ANSWERS = ROOT_DIR / "data" / "eval" / "answers.jsonl"
ARMS = ("no-check", "self-check")


def run_question(
    row: dict,
    reference: str,
    pipeline: RetrievalPipeline,
    llm: TextGenerator,
    judge: TextGenerator,
    log: Callable[[str], None] = print,
) -> dict:
    """Retrieve, answer, self-check and judge one gold question."""
    record = {"id": row["id"], "question": row["question"], "answerable": bool(row["evidence"])}

    try:
        context = pipeline.retrieve(row["question"]).context
        answer = llm.generate(build_prompt(row["question"], context)).strip()
    except Exception as error:
        log(f"  {row['id']} failed: {type(error).__name__}")
        return record | {"failed": True}

    if not answer:
        log(f"  {row['id']} failed: empty reply")
        return record | {"failed": True}

    record |= {"failed": False, "answer": answer, "abstained": is_abstention(answer)}

    if record["answerable"]:
        covers = evidence_matcher(row["evidence"])
        found = set().union(*(covers(p.source, p.text) for p in context)) if context else set()
        record["evidence_retrieved"] = len(found) / len(row["evidence"])
        record["reference"] = reference

    if record["abstained"]:
        return record

    verdict, event = verify_answer(row["question"], answer, context, llm)
    correction = getattr(llm, "latency_correction_ms", 0.0)
    record |= {"verdict": verdict, "verify_ms": round(event.latency_ms + correction, 1)}

    if record["answerable"]:
        record["judge"] = judge_answer(
            row["question"],
            reference,
            answer,
            context,
            judge,
            on_error=lambda error: log(f"  {row['id']} judge failed: {type(error).__name__}"),
        )

    return record


def _rate(values: list[float]) -> tuple[float | str, float | str, float | str]:
    """Mean with its 95% bootstrap interval, or blanks when there is nothing to average."""
    if not values:
        return "", "", ""

    low, high = bootstrap_ci(values)
    return round(float(np.mean(values)), 4), round(low, 4), round(high, 4)


def summarize(records: list[dict]) -> list[dict]:
    """One row per arm. Failed and unjudged questions are counted, not scored."""
    done = [r for r in records if not r["failed"]]
    rows = []

    for arm in ARMS:
        correct, faithful, false_abstain, unanswerable = [], [], [], []
        unjudged = 0

        for record in done:
            withheld = arm == "self-check" and record.get("verdict") == "unsupported"
            abstained = record["abstained"] or withheld

            if not record["answerable"]:
                unanswerable.append(float(abstained))
                continue

            false_abstain.append(float(abstained))

            if abstained:
                correct.append(0.0)
            elif record.get("judge") is None:
                unjudged += 1
            else:
                correct.append(float(record["judge"]["correct"]))
                faithful.append(float(record["judge"]["faithful"]))

        row = {"arm": arm, "questions": len(records), "failed": len(records) - len(done)}
        row["unjudged"] = unjudged

        for name, values in (
            ("correct", correct),
            ("faithful", faithful),
            ("false_abstention", false_abstain),
            ("unanswerable_abstention", unanswerable),
        ):
            row[name], row[f"{name}_low"], row[f"{name}_high"] = _rate(values)

        rows.append(row)

    return rows


def check_report(records: list[dict]) -> dict:
    """How the self-check verdicts line up with the judge."""
    checked = [r for r in records if "verdict" in r]
    judged = [r for r in checked if r.get("judge") is not None]
    flagged = ("partial", "unsupported")
    bad = [r for r in judged if not r["judge"]["faithful"]]
    good = [r for r in judged if r["judge"]["faithful"]]
    times = [r["verify_ms"] for r in checked]

    return {
        "verdicts": dict(Counter(r["verdict"] for r in checked)),
        "unfaithful_flagged": f"{sum(r['verdict'] in flagged for r in bad)}/{len(bad)}",
        "faithful_flagged": f"{sum(r['verdict'] in flagged for r in good)}/{len(good)}",
        "extra_p50_ms": round(float(np.percentile(times, 50)), 1) if times else None,
        "extra_p95_ms": round(float(np.percentile(times, 95)), 1) if times else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge generated answers.")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--variant", choices=list(VARIANTS), default="hybrid-tinybert")
    parser.add_argument("--limit", type=int, help="first N questions only, for a quick check")
    args = parser.parse_args()

    load_dotenv(ROOT_DIR / ".env")
    missing = [name for name in ("GROQ_API_KEY", "GEMINI_API_KEY") if not os.getenv(name)]

    if missing:
        raise SystemExit(f"Set {' and '.join(missing)} in .env first.")

    cache_dir = ROOT_DIR / ".cache"
    results = ROOT_DIR / "results"
    results.mkdir(exist_ok=True)
    gold = [row for row in read_gold(GOLD) if row["split"] == args.split]
    references = {row["id"]: row["answer"] for row in read_gold(ANSWERS)}

    if args.limit:
        gold = gold[: args.limit]

    config = VARIANTS[args.variant]
    llm = CachedGenerator(GroqGenerator(), cache_dir / "generation.json")
    judge = CachedGenerator(GeminiJudge(), cache_dir / "judge.json")
    pipeline = build_pipeline(
        build_store(ROOT_DIR / "data" / "docs"),
        config,
        cache_dir=cache_dir,
        generator=llm if config.use_hyde else None,
    )
    stem = f"generation_{args.split}" + ("_partial" if args.limit else "")
    records = []

    with (results / f"{stem}.jsonl").open("w", encoding="utf-8") as handle:
        for number, row in enumerate(gold, start=1):
            print(f"[{number}/{len(gold)}] {row['id']}", flush=True)
            record = run_question(row, references.get(row["id"], ""), pipeline, llm, judge)
            records.append(record)
            handle.write(json.dumps(record) + "\n")
            handle.flush()

    info = {
        "split": args.split,
        "variant": args.variant,
        "generator": llm.inner.model,
        "judge": judge.inner.model,
        "gold_sha256": _digest(GOLD),
        "answers_sha256": _digest(ANSWERS),
    }
    rows = [info | row for row in summarize(records)]
    save_csv(rows, results / f"{stem}.csv")

    for row in rows:
        print(
            f"{row['arm']}: correct={row['correct']} faithful={row['faithful']} "
            f"false_abstention={row['false_abstention']} "
            f"unanswerable_abstention={row['unanswerable_abstention']} "
            f"failed={row['failed']} unjudged={row['unjudged']}"
        )

    print(f"self-check: {check_report(records)}")
    print(f"Wrote results/{stem}.csv and results/{stem}.jsonl")


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()[:12]


if __name__ == "__main__":
    main()
