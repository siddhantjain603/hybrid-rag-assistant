# Hybrid RAG Assistant

A question-answering system over a document set, built to answer one question with
numbers: **which retrieval strategy actually works better, and at what cost?**

It compares eight retrieval variants on two corpora, answers with source citations,
says so when the documents do not contain the answer, and falls back to another
model when an LLM call fails.

**Live app:** https://hybrid-rag-assistant-hyaxgv8qxu46pl5dwygczz.streamlit.app/

------------------------------------------------------------------------

## Results

Test split, run once after the question set was frozen. Latency is retrieval p50 on a
GitHub Actions CPU runner.

### Custom corpus (30 test questions)

| Variant | Recall@5 | MRR@5 | nDCG@5 | p50 |
|---|---|---|---|---|
| bm25 | 0.73 | 0.66 | 0.68 | <1 ms |
| dense-minilm | 0.83 | 0.60 | 0.66 | 11 ms |
| dense-bge | 0.80 | 0.61 | 0.66 | 21 ms |
| hybrid-rrf | 0.85 | 0.66 | 0.70 | 11 ms |
| hybrid-tinybert | 0.90 | 0.81 | 0.83 | 79 ms |
| hybrid-minilm-l12 | 0.92 | 0.86 | 0.87 | 975 ms |
| hybrid-parent-child * | 0.95 | 0.89 | 0.91 | 959 ms |
| hybrid-hyde | 0.68 | 0.56 | 0.59 | 485 ms |

### BEIR SciFact (300 test queries)

| Variant | Recall@5 | MRR@5 | nDCG@5 | p50 |
|---|---|---|---|---|
| bm25 | 0.72 | 0.63 | 0.65 | 16 ms |
| dense-minilm | 0.74 | 0.60 | 0.63 | 30 ms |
| dense-bge | 0.76 | **0.67** | 0.69 | 57 ms |
| hybrid-rrf | 0.76 | 0.64 | 0.67 | 56 ms |
| hybrid-tinybert | 0.73 | 0.64 | 0.65 | 211 ms |
| hybrid-minilm-l12 | 0.74 | 0.64 | 0.66 | 2.7 s |
| hybrid-parent-child | 0.74 | 0.64 | 0.66 | 2.7 s |
| hybrid-hyde | **0.79** | 0.66 | 0.69 | 575 ms |

\* Parent-child is scored on the larger parent passages, so it is not directly
comparable with the other rows. On SciFact each abstract is a single passage, so it
matches `hybrid-minilm-l12`.

![Test split with 95% intervals](results/ablation_test.png)

### Findings

-   **No single strategy wins on both corpora.** Reranking helps a lot on the custom
    corpus and does not help on SciFact.
-   **Hybrid is not automatically better.** On SciFact, `dense-bge` alone has a higher
    MRR@5 than any hybrid variant.
-   **TinyBERT is the app default.** On the custom test set it lifts MRR@5 from 0.66 to
    0.81 for about 70 ms more. MiniLM-L12 adds a little more and is about 12 times
    slower.
-   **HyDE depends on the corpus.** It has the best Recall@5 on SciFact and the worst
    result on the custom corpus.

### How much to trust these numbers

-   The custom set is small. 95% bootstrap intervals are wide (for example MRR@5
    0.51–0.80 for `hybrid-rrf` and 0.68–0.92 for `hybrid-tinybert`), so small gaps are
    not meaningful.
-   Dev and test disagree on some points: TinyBERT added almost nothing on the custom
    dev split (0.75 to 0.76) and much more on test.
-   Retrieval parameters were not tuned. Before the test run, the HyDE prompt was given
    domain context, and a bug that returned empty HyDE passages was fixed using dev
    results.
-   Generation quality (faithfulness, correctness) has not been evaluated yet.

Full numbers, intervals and per-stage latency:
[test](results/ablation_test.csv) ·
[dev](results/ablation_dev.csv) ·
[dev chart](results/ablation_dev.png)

------------------------------------------------------------------------

## How it works

``` mermaid
flowchart TD
    Q[Question] --> C{Semantic cache}
    C -- hit --> A[Cached answer]
    C -- miss --> H[HyDE, optional]
    H --> B[BM25 top 50]
    H --> D[Dense top 50]
    B --> F[RRF fusion, top 20]
    D --> F
    F --> R[Cross-encoder rerank, optional]
    R --> X[Top 5, child or parent passages]
    X --> L[LLM with fallback]
    L --> V[Grounding check, optional]
    V --> O[Cited answer or abstention]
```

`bm25` and `dense-*` variants use one retriever and skip fusion.

| Stage | Details |
|---|---|
| Chunking | Heading-aware. Parents up to 600 tokens, children up to 200 tokens with 40 overlap |
| BM25 | Custom implementation that keeps technical identifiers |
| Dense | `all-MiniLM-L6-v2` or `bge-small-en-v1.5`, embeddings cached on disk |
| Fusion | Reciprocal Rank Fusion, `k = 60` |
| Reranking | FlashRank `ms-marco-TinyBERT-L-2-v2` or `ms-marco-MiniLM-L-12-v2` |
| HyDE | A short hypothetical passage is used for dense search. BM25 keeps the question. Falls back to the question on failure |
| Context | Parent passages are deduplicated and limited to 2000 tokens |
| Semantic cache | Reused from [P1](https://github.com/siddhantjain603/semantic-cache-assistant), cosine distance threshold 0.25, one per variant and session |
| Answer | Cites `[Source n]`, or replies "I could not find this in the documents." |
| Grounding check | A second LLM call returns grounded, partial or unsupported. Unsupported answers are withheld. If the check fails, the answer is shown as unchecked |

### Model fallback

The app calls models through LiteLLM and moves on when a call fails or returns
nothing: `gpt-oss-120b` (Groq) → `gpt-oss-20b` (Groq) → Gemini Flash-Lite. Providers
without an API key are skipped, and the answer shows which model wrote it.

Evaluation does **not** fall back. It uses one fixed model so that numbers stay
comparable.

------------------------------------------------------------------------

## The app

-   **Ask:** choose a variant, ask a question, see the cited answer, sources and time
    per stage. Each session is limited to 20 questions to protect the free quota.
    The **Grounding check** toggle is off by default and adds one LLM call.
-   **Retrieval Lab:** compare the ranking and latency of two variants side by side.
-   **Results:** the evaluation tables and charts, read from `results/`.
    Retrieval quality metrics are in this README, not in the app.

-   **API:** the same code behind HTTP, see below.

### API

``` powershell
uv run uvicorn backend.app.api.main:app
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | The process is alive. Loads no models and calls no LLM |
| `GET /variants` | The eight variant names and the default |
| `POST /ask` | `{"question": "...", "variant": "hybrid-tinybert", "grounding_check": false}` returns the answer, citations, grounding verdict, model and per-stage trace |

Invalid input gives 422, a missing API key 503 and a failed LLM call 502. There is no
rate limit or authentication yet, so do not expose it publicly as it is. Interactive docs
are at `/docs`.

### Docker

``` powershell
docker build -t hybrid-rag-api .
docker run -p 8000:8000 --env-file .env hybrid-rag-api
```

Keys are passed at run time and never copied into the image. Models download on the first
request, so the first answer is slow.

Image size: the locked `torch` is the CUDA build, which brings several GB of `nvidia-*`
packages that a CPU-only API never uses. The Dockerfile swaps in the CPU wheel and removes
those packages in the same build step, so they never enter an image layer. It also avoids a
recursive `chown`, which would have copied the whole virtual environment a second time. A
first build on a laptop with a small disk failed while unpacking, which is what led to this.
This version was built and run locally, and `/health` and `/ask` both answered.

------------------------------------------------------------------------

## Run it locally

Needs Python 3.13 and [uv](https://docs.astral.sh/uv/).

``` powershell
git clone https://github.com/siddhantjain603/hybrid-rag-assistant.git
cd hybrid-rag-assistant
uv sync
Copy-Item .env.example .env   # then add your keys to .env
uv run streamlit run frontend/app.py
```

| Variable | Needed for |
|---|---|
| `GROQ_API_KEY` | Answers and HyDE |
| `GEMINI_API_KEY` | Optional last fallback, and the evaluation judge |
| `GROQ_MODEL`, `GROQ_FALLBACK_MODEL`, `GEMINI_MODEL`, `GEMINI_JUDGE_MODEL` | Optional model overrides |

Never commit `.env`. On Streamlit Community Cloud, put the same names in **Secrets**.
The first load downloads and warms the models, so it is slow.

### Tests and checks

``` powershell
uv run pytest -m "not slow" -q
uv run pytest -m slow -q          # downloads real models
uv run ruff check .
uv run ruff format --check .
```

### Smoke scripts

``` powershell
uv run python -m scripts.smoke_retrieval   # BM25 and dense
uv run python -m scripts.smoke_hybrid      # all eight variants
```

------------------------------------------------------------------------

## Evaluation

**Corpora**

-   **Custom:** 27 Markdown documents on RAG and LLM topics. 60 answerable questions
    (30 dev, 30 test), including 12 harder paraphrased ones, and 8 unanswerable ones.
    A question is matched on the evidence text, not on chunk IDs.
-   **BEIR SciFact:** scientific claims with document-level relevance judgments,
    downloaded on first use. Dev is a seeded sample of 100 training queries, test is
    all 300 test queries.

**Metrics:** Recall@5, MRR@5, binary nDCG@5 with seeded bootstrap intervals, and
p50/p95 latency. Failed queries and HyDE fallbacks are counted.

``` powershell
uv run python -m scripts.evaluate                   # dev, both corpora
uv run python -m scripts.evaluate --corpus custom   # custom only
uv run python -m scripts.evaluate --resume          # continue an interrupted run
uv run python -m scripts.evaluate --split test      # test split
```

Reranking SciFact is slow on a laptop. The **Evaluate retrieval** GitHub Actions
workflow runs the same command: add `GROQ_API_KEY` as a repository secret and push a
change to `.github/eval-args` on the `m4-evaluation` branch. Results are committed to
the `eval-results` branch.

### Generation quality

``` powershell
uv run python -m scripts.evaluate_generation                # dev split
uv run python -m scripts.evaluate_generation --split test   # final run only
```

Each question is answered once by `gpt-oss-120b`, then scored with and without the
grounding check, so the check is the only difference between the two. Gemini judges
**faithfulness** (claims supported by the retrieved sources) and **correctness** (matches
the [reference answer](docs/answers_review.md)). Abstentions are scored without a judge:
on an answerable question they count as a false abstention, on an unanswerable one as
correct behaviour. The script also reports the extra latency of the check, and how often
the check flagged answers that the judge called unfaithful.

It needs `GROQ_API_KEY` and `GEMINI_API_KEY`. One split uses a large part of Groq's daily
free token limit, so run dev and test on different days. The **Evaluate generation**
workflow runs it on push of `.github/eval-gen-args` on the `m5-selfcheck` branch.

#### Results

**Dev split, 34 questions.** With and without the
grounding check: correct 0.97 in both, faithful 1.0, false abstention 0.03 (one question, a
retrieval miss), all 4 unanswerable questions abstained. The check costs about 415 ms at the
median and 718 ms at p95. It flagged nothing, because the answers were already good. So dev
cannot show what the check is worth, and I built a stress test.

**Test split, run once** (after the dev run and the stress test; the test split was not used for
any tuning). Without and with the check: correct 0.966 (28 of 29 judged), faithful 1.0, false
abstention 0.033, all unanswerable questions abstained. One answer could not be judged because
the judge model returned a 503, so 29 of 30 were scored. The check flagged 0 of 28 faithful
answers, at a median cost of 335 ms (p95 432 ms). No answer was unfaithful, so the test split
cannot measure how many bad answers the check catches; the stress test does that.

**Stress test.** 30 questions, three kinds of case, each with a label known by construction
(the 30 are from the answerable set, so the numbers are on a small sample):

| Case | What it is | Flagged (95% interval) | Grounded | Partial | Unsupported |
|---|---|---|---|---|---|
| clean | reference answer, its own evidence | 10% [0, 23] (**false alarms**) | 27 | 2 | 1 |
| fabricated | same answer plus an invented claim | 100% [100, 100] | 0 | 26 | 4 |
| wrong-source | reference answer, sources of an unrelated question | 83% [70, 97] | 5 | 0 | 25 |

All 90 checks ran, none ended as `unknown`. (An interval of [100, 100] only means no resample had a miss. With 30 cases, 30 of 30 is still compatible with a true rate of about 90%.) "Flagged" means partial or unsupported. Read it
carefully:

- The check **notices** every invented claim, but it mostly says *partial*, not *unsupported*.
  Only *unsupported* withholds an answer, so only 4 of the 30 fabricated answers would have been
  withheld. The rest are shown with a "partly supported" marker.
- It is strong when the sources are about something else (25 of 30 withheld).
- It raised 3 false alarms on 30 good answers, and 1 of them would have withheld a correct answer.
- The invented claims are of one simple kind ("introduced in 2015, required by ISO 27001"). A
  subtler fabrication may be caught less often. The same model family generates and checks, so
  this is a favourable test.

The first stress runs were cut short by Groq's daily token limit (many cases ended `unknown`).
This run used cached verdicts plus fresh quota, and is the one reported.

------------------------------------------------------------------------

## Project structure

``` text
backend/app/
  api/          FastAPI routes
  core/         chunking, BM25, dense, fusion, rerank, HyDE, context, cache, LLM
  schemas/      the eight variant configurations
  services/     retrieval pipeline and answer generation
  evaluation/   metrics, datasets, runner, judge
backend/tests/  tests with fake models
frontend/       Streamlit app, Retrieval Lab and Results
scripts/        evaluation and smoke scripts
data/           documents, gold questions and reference answers
results/        evaluation reports
docs/           design notes (architecture.md describes the current design)
```

------------------------------------------------------------------------

## Status

| Milestone | State |
|---|---|
| M1 Corpus and chunking | Done |
| M2 Retrievers and shared interface | Done |
| M3 Hybrid, reranking, HyDE, parent-child | Done |
| M4 Evaluation and ablation | Done |
| M5 Generation and judging | Done. Self-check, judge, reference answers (reviewed), dev run, stress test and the one test-split run are done |
| M6 Streamlit app and cache | Done. A Results page shows the evaluation tables |
| M7 FastAPI, Docker, release `v1.0.0` | Done. FastAPI is tested, the Docker image was built and run locally (`/health` and `/ask` answered), docs are written and `v1.0.0` is released |

**Out of scope for this project:** guardrails and PII protection (P3), tool use and
agents (P4).

## License

MIT. See [LICENSE](LICENSE).
