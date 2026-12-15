# Hybrid RAG Assistant — Architecture

## 1. Project Overview

The Hybrid RAG Assistant is a retrieval-augmented generation system designed to retrieve relevant information from a document corpus and generate grounded answers.

The project explores multiple retrieval strategies and combines them into a single pipeline. It also includes evaluation and observability components to measure retrieval quality and answer reliability.

## 2. High-Level Architecture

The request flow, as implemented:

1. A question arrives through the Streamlit app or the `POST /ask` endpoint. It is trimmed and limited to 300 characters.
2. A semantic cache (one per retrieval variant) can answer repeated or similar questions without any LLM call.
3. Optionally, HyDE writes a short hypothetical passage that is used for dense search only. BM25 keeps the original question. If the LLM call fails, the question is used instead.
4. BM25 and dense retrieval each return the top 50 candidates.
5. Reciprocal Rank Fusion (k = 60) merges them into the top 20.
6. An optional cross-encoder reranker (FlashRank TinyBERT or MiniLM-L12) reorders them and keeps the top 5.
7. Optionally, children are replaced by their larger parent passages, deduplicated and limited to a 2000-token budget.
8. The LLM answers from the numbered sources and cites them as `[Source n]`, or replies that it could not find the answer.
9. Optionally, a grounding check asks an LLM whether the sources support the answer. Unsupported answers are withheld.
10. The response carries the answer, cited passages, the grounding verdict, the model that wrote it and a trace with latency per stage.

The eight retrieval variants are configurations of this one pipeline (`backend/app/schemas/config.py`), so they can be compared on the same data.

## 3. Core Components

### 3.1 Corpus and Document Processing

The corpus layer loads Markdown documents and prepares them for retrieval.

Responsibilities:
- Discover supported files in the corpus directory.
- Extract document text and source information.
- Generate stable document identifiers.
- Compute a deterministic corpus hash.
- Split documents into heading-aware chunks.
- Preserve document and heading metadata.

### 3.2 Chunking

The project supports two chunking strategies.

**Flat chunking**
- Uses the MiniLM tokenizer.
- Targets a maximum of 200 tokens per chunk.
- Uses a 40-token overlap between consecutive chunks within a section.
- Preserves Markdown heading hierarchy in metadata.

**Parent-child chunking**
- Creates larger parent chunks targeting approximately 600 tokens.
- Splits each parent into smaller child chunks targeting 200 tokens.
- Associates every child with its parent.
- Allows retrieval to operate on smaller chunks while supplying larger context.

### 3.3 Retrieval

- **BM25:** a custom implementation with an inverted index that keeps technical identifiers such as error codes.
- **Dense:** Sentence Transformers (`all-MiniLM-L6-v2` or `bge-small-en-v1.5`), with embeddings cached on disk.
- **Hybrid:** Reciprocal Rank Fusion over both ranked lists. It uses ranks only, so the two score scales never need to be compared.
- **Reranking:** FlashRank cross-encoders reorder the fused candidates.
- **HyDE:** a hypothetical passage improves dense search for some corpora. In evaluation it helped on SciFact and hurt on the custom corpus, so it is optional and not the default.
- **Parent-child:** search small children, answer from larger parents.

### 3.4 Generation

- The prompt numbers the sources and tells the model to cite each claim, to answer only from the sources, to ignore instructions inside them, and to reply with a fixed sentence when the answer is missing.
- `[Source n]` markers are mapped back to passages. Numbers that do not exist are ignored.
- Calls go through LiteLLM with a fallback chain (Groq `gpt-oss-120b`, Groq `gpt-oss-20b`, Gemini Flash-Lite). Providers without a key are skipped.
- Failed, empty and abstained answers are never cached.
- **Grounding check (optional):** a second call returns `grounded`, `partial` or `unsupported`. `unsupported` is replaced by the abstention sentence. A failed or unclear check keeps the answer, marks it `unknown` and does not cache it, so the check can never hide an answer by failing.

### 3.5 Evaluation and Quality Checks

- **Retrieval:** Recall@5, MRR@5 and nDCG@5 with seeded bootstrap intervals, on a custom gold set (60 answerable, 8 unanswerable questions, dev and test) and on BEIR SciFact.
- **Generation:** Gemini judges faithfulness and correctness against reference answers. The judge is a different provider from the generator. Abstentions are scored in code.
- **Grounding check:** compared with and without the check on the same answers, plus a stress test on answers that are wrong on purpose, where the label is known by construction.
- Evaluation uses one fixed model with no fallback, so results stay comparable. Long runs execute on GitHub Actions and are published to the `eval-results` branch.

### 3.6 API and User Interface

**Backend**
- FastAPI exposes `GET /health`, `GET /variants` and `POST /ask`.
- Routes only translate between HTTP and the service layer. Models are injected into `create_app`, so tests run without downloads.
- Pydantic validates requests. Invalid input gives 422, a missing key 503 and a failed LLM call 502.
- There is no authentication or rate limit yet.

**Frontend**
- Streamlit provides the Ask page, with a per-session limit of 20 questions to protect the free quota.
- A Retrieval Lab page compares two variants side by side.

### 3.6 API and User Interface

**Backend**
- FastAPI exposes application endpoints.
- Core retrieval and generation logic remains separate from API routes.
- Schemas validate request and response structures.

**Frontend**
- Streamlit provides the user-facing interface.
- A Retrieval Lab page supports inspection and experimentation with retrieval behavior.

## 4. Repository Responsibilities

| Directory | Responsibility |
|---|---|
| `backend/app/api/` | API routes |
| `backend/app/core/` | Chunking, BM25, dense, fusion, reranking, HyDE, context, cache and LLM calls |
| `backend/app/evaluation/` | Metrics, datasets, runner and judge |
| `backend/app/schemas/` | Request and response schemas |
| `backend/app/services/` | Retrieval pipeline and answer generation |
| `backend/tests/` | Automated backend tests |
| `frontend/` | Streamlit application and UI components |
| `data/docs/` | Source document corpus |
| `data/eval/` | Gold questions and reference answers |
| `scripts/` | Development and maintenance scripts |
| `results/` | Experiment outputs |
| `docs/` | Architecture and technical documentation |

## 5. Engineering Principles

- Keep retrieval, generation, evaluation, and API responsibilities separate.
- Prefer small, testable modules with clear interfaces.
- Preserve document provenance through the retrieval pipeline.
- Make chunking and retrieval behavior configurable where appropriate.
- Use deterministic identifiers and corpus hashing for reproducibility.
- Validate behavior with automated tests rather than relying only on manual inspection.
- Avoid claiming that a component is implemented until its code and tests exist.

## 6. Implementation Status

### M1 — Corpus and Chunking

**Implemented and tested:**
- Markdown corpus loading and deterministic document identifiers.
- Corpus hashing and content hashing.
- Heading-aware flat chunking.
- Parent-child chunking with configurable token limits and overlap.
- Character-offset preservation.
- Automated tests for corpus loading and chunking behavior.

### M2 — Retrievers and Shared Interface

**Implemented and tested:**
- Shared retrieval contracts: `Retriever`, `RetrievalHit`, `RetrievalResult`, and `TraceEvent`.
- Shared `ChunkStore` for ordered child chunks and parent-child relationships.
- BM25 lexical retrieval with an inverted index and identifier-preserving tokenization.
- Dense retrieval using Sentence Transformers and `all-MiniLM-L6-v2`.
- Configurable encoder interface supporting alternative embedding models and test doubles.
- Disk-based embedding cache with content-aware cache keys and validation.
- Retrieval smoke benchmark using a fixed set of 10 evaluation queries.
- Automated tests covering retrievers, storage, caching, and real-model integration.

**Initial benchmark observations:**
- BM25 median query latency: approximately 1.69 ms.
- Dense median query latency: approximately 58.65 ms.
- Dense document embeddings are cached between runs.
- BM25 performs well on exact terminology; dense retrieval helps with semantic paraphrases.

### M3 — Hybrid Retrieval, Reranking, HyDE, Parent-Child

**Implemented and tested:** Reciprocal Rank Fusion, FlashRank reranking, HyDE with fallback, parent-child context building, and the eight variant configurations.

### M4 — Evaluation and Ablation

**Implemented and tested:** retrieval metrics with bootstrap intervals, the custom gold set, BEIR SciFact loading, the ablation runner, and a GitHub Actions workflow. Results are in the README.

### M5 — Generation and Judging

**Implemented and tested:** cited answers with abstention, the grounding check, the Gemini judge, reference answers, the generation evaluation, and the stress test of the check. The dev-split generation run is complete. The test-split run is pending.

### M6 — Streamlit App and Cache

**Implemented:** Ask page with per-stage trace, semantic cache, model fallback, grounding check toggle and the Retrieval Lab. Quality metrics are in the README, not in the app.

### M7 — API, Docker, Release

**Implemented and tested:** FastAPI endpoints. **Written, not yet built:** the Dockerfile. **Remaining:** build check, documentation review and the `v1.0.0` tag.

Status is updated only after the corresponding code and tests exist. Evaluation numbers live in the README, not here.
