# Hybrid RAG Assistant

An evaluation-first Retrieval-Augmented Generation (RAG) platform
designed to investigate how different retrieval strategies affect
retrieval quality, answer quality, and system latency.

The project implements and compares lexical retrieval, dense retrieval,
hybrid search, reciprocal rank fusion, cross-encoder reranking, HyDE,
and parent-child retrieval using a modular Python architecture.

> **Project Focus:** Build a measurable RAG system where retrieval
> improvements are demonstrated through independent evaluation rather
> than subjective examples or self-generated scores.
>
> **Engineering Approach:** Controlled experiments, manually authored
> gold labels, reproducible evaluation, confidence intervals, and
> per-stage latency measurement.

------------------------------------------------------------------------

## Overview

Traditional RAG implementations often demonstrate that a system can
retrieve documents and generate answers, but they do not necessarily
establish whether one retrieval strategy performs better than another.

Hybrid RAG Assistant addresses this problem by building a common
retrieval interface and evaluating multiple retrieval configurations
against independent ground-truth datasets.

The system has two primary objectives:

1.  **Retrieval Engineering:** Implement and compare different retrieval
    strategies under a consistent pipeline.
2.  **Evaluation Engineering:** Measure retrieval quality, generation
    quality, and latency using independent evaluation data.

The final application will expose the retrieval pipeline through a
Streamlit interface and a FastAPI backend.

## How It Works

The planned RAG workflow:

1.  Load and process documents from the knowledge corpus.
2.  Split documents into heading-aware chunks.
3.  Optionally create parent-child chunk relationships.
4.  Index documents using BM25 and dense embedding representations.
5.  Retrieve relevant chunks using a configurable retrieval strategy.
6.  Optionally apply hybrid fusion, reranking, HyDE, or parent-child
    context expansion.
7.  Pass retrieved context to the Groq LLM for answer generation.
8.  Generate answers with source citations and an abstention rule.
9.  Optionally run a grounding self-check.
10. Evaluate generated answers using an independent Gemini judge.
11. Record retrieval results, evaluation metrics, and stage-level
    latency.

The retrieval engine will also expose a reusable interface for future
projects.

------------------------------------------------------------------------

## Project Goals

-   Implement interchangeable retrieval strategies.
-   Compare BM25 against dense retrieval.
-   Evaluate MiniLM and BGE-small embedding models.
-   Implement hybrid retrieval using Reciprocal Rank Fusion.
-   Evaluate cross-encoder reranking using FlashRank.
-   Implement HyDE-based query expansion.
-   Implement parent-child retrieval with controlled context expansion.
-   Build an independent gold-label evaluation harness.
-   Evaluate on both a custom knowledge corpus and a public benchmark.
-   Measure retrieval quality using Recall@5, MRR, and nDCG@5.
-   Calculate seeded bootstrap confidence intervals.
-   Measure p50 and p95 latency at individual pipeline stages.
-   Evaluate generated answers using Gemini.
-   Integrate the P1 Semantic Cache Assistant before generation.
-   Expose the system through Streamlit and FastAPI.
-   Maintain automated tests, CI, and technical documentation.

------------------------------------------------------------------------

## Technology Stack

  -----------------------------------------------------------------------
  Component               Technology              Purpose
  ----------------------- ----------------------- -----------------------
  Language                Python 3.13             Application development

  Environment Management  uv                      Dependency and
                                                  environment management

  Lexical Retrieval       rank-bm25               BM25 document retrieval

  Embeddings              Sentence Transformers   Dense vector
                                                  representations

  Embedding Models        all-MiniLM-L6-v2,       Dense retrieval
                          BGE-small               comparison

  Vector Operations       NumPy                   Similarity calculations

  Hybrid Retrieval        Reciprocal Rank Fusion  Combine BM25 and dense
                                                  rankings

  Reranking               FlashRank               Cross-encoder reranking

  LLM Provider            Groq                    Answer generation and
                                                  HyDE

  Generation Model        openai/gpt-oss-120b     RAG response generation

  Evaluation Judge        Google Gemini           Faithfulness and
                                                  correctness evaluation

  Backend                 FastAPI                 RAG service API

  Frontend                Streamlit               Interactive retrieval
                                                  laboratory

  Data Validation         Pydantic                Typed configuration and
                                                  schemas

  Document Processing     pypdf                   PDF document support

  Configuration           python-dotenv           Environment variable
                                                  management

  Testing                 Pytest                  Automated testing

  Code Quality            Ruff                    Linting and formatting

  CI                      GitHub Actions          Automated quality
                                                  checks
  -----------------------------------------------------------------------

**Cost Philosophy:** Use local embedding and reranking models wherever
practical, and free-tier LLM APIs for generation and evaluation. Actual
API availability and rate limits will be documented during
implementation.

------------------------------------------------------------------------

## Architecture

The project follows a modular backend/frontend architecture, consistent
with the structure used in the Semantic Cache Assistant.

### High-Level Architecture

``` mermaid
flowchart TD
    U[User] --> F[Streamlit Frontend]
    F --> API[FastAPI Backend]
    API --> R[RAG Pipeline]

    R --> C[Corpus and Chunking]
    C --> I[Retrieval Indexes]

    I --> B[BM25 Retrieval]
    I --> D[Dense Retrieval]

    B --> H[Hybrid Fusion - RRF]
    D --> H

    H --> RR[FlashRank Reranking]
    RR --> X[Optional HyDE / Parent-Child]

    X --> G[Groq Generator]
    G --> SC[Optional Self-Check]
    SC --> O[Answer with Citations]

    O --> J[Gemini Evaluation]
    R --> T[Pipeline Traces and Metrics]
    J --> E[Evaluation Results]
```

This diagram represents the intended system. Components will be
implemented and verified milestone by milestone.

### Backend Architecture

The backend contains the core retrieval engine, API layer, schemas, and
application services.

``` text
backend/
└── app/
    ├── api/
    │   └── routes/
    ├── core/
    │   ├── interfaces.py
    │   ├── chunking.py
    │   ├── corpus.py
    │   ├── retrieval_bm25.py
    │   ├── retrieval_dense.py
    │   ├── hybrid.py
    │   ├── reranker.py
    │   ├── hyde.py
    │   ├── parent_child.py
    │   ├── metrics.py
    │   ├── generator.py
    │   ├── selfcheck.py
    │   ├── judge.py
    │   ├── rag.py
    │   └── cache_adapter.py
    ├── schemas/
    ├── services/
    ├── dependencies.py
    └── main.py
```

### Frontend Architecture

``` text
frontend/
├── app.py
├── pages/
│   └── 1_Retrieval_Lab.py
├── components/
└── utils/
    ├── theme.py
    └── loader.py
```

The frontend will provide:

-   Project overview and pipeline explanation.
-   Retrieval Lab for experimenting with retrieval strategies.
-   Retrieval result inspection.
-   Retrieved document and chunk visualization.
-   Ranking and reranking comparison.
-   Latency and evaluation metric visualization.
-   Configuration selection for supported retrieval variants.

### Evaluation Architecture

Evaluation is deliberately separated from the generation pipeline.

``` text
Evaluation Dataset
       |
       v
Gold Questions and Evidence
       |
       v
Retrieval Configuration
       |
       v
Retrieved Documents
       |
       v
Gold-label Comparison
       |
       v
Retrieval Metrics
       |
       v
Bootstrap Confidence Intervals
       |
       v
Ablation Results
```

Generation evaluation follows a separate process:

``` text
Retrieved Context
       |
       v
Groq Answer Generator
       |
       v
Generated Answer
       |
       v
Gemini Evaluation Judge
       |
       v
Faithfulness and Correctness
       |
       v
Cached Evaluation Results
```

The generator's answer will never be used as its own ground truth.

------------------------------------------------------------------------

## Retrieval Strategies

The project will implement eight retrieval configurations.

  -----------------------------------------------------------------------
  \#                      Configuration           Description
  ----------------------- ----------------------- -----------------------
  1                       BM25                    Lexical retrieval using
                                                  keyword matching

  2                       Dense MiniLM            Semantic retrieval
                                                  using MiniLM embeddings

  3                       Dense BGE               Semantic retrieval
                                                  using BGE-small
                                                  embeddings

  4                       Hybrid RRF              BM25 and MiniLM
                                                  combined using
                                                  Reciprocal Rank Fusion

  5                       Hybrid + TinyBERT       Hybrid retrieval
                                                  followed by FlashRank
                                                  TinyBERT reranking

  6                       Hybrid + MiniLM-L12     Hybrid retrieval
                                                  followed by FlashRank
                                                  MiniLM-L12 reranking

  7                       Hybrid + Parent-Child   Hybrid retrieval,
                                                  reranking, and
                                                  parent-context
                                                  expansion

  8                       Hybrid + HyDE           Hybrid retrieval with
                                                  hypothetical document
                                                  expansion
  -----------------------------------------------------------------------

### 1. BM25 Retrieval

BM25 provides a lexical retrieval baseline.

It will support:

-   Lowercase normalization.
-   Stopword removal.
-   Preservation of technical identifiers.
-   Retrieval of the top-k relevant chunks.
-   Ranking based on lexical relevance.

Technical identifiers such as `CACHE_DISTANCE_THRESHOLD` will be
preserved as searchable tokens.

### 2. Dense Retrieval

Dense retrieval uses Sentence Transformers to convert queries and
document chunks into vector representations.

Two embedding models will be evaluated:

-   all-MiniLM-L6-v2
-   BGE-small

The implementation will use normalized embeddings and cosine similarity.

Embeddings will be cached on disk using corpus and model identifiers to
avoid unnecessary recomputation.

### 3. Hybrid Retrieval

Hybrid retrieval combines BM25 and dense retrieval using Reciprocal Rank
Fusion.

The planned implementation:

-   Retrieve the top 50 candidates from BM25.
-   Retrieve the top 50 candidates from dense search.
-   Combine rankings using RRF with k = 60.
-   Produce a fused candidate list.
-   Pass the top 20 candidates to the next pipeline stage.

### 4. Cross-Encoder Reranking

FlashRank will rerank the candidates using two models:

-   ms-marco-TinyBERT-L-2-v2
-   ms-marco-MiniLM-L-12-v2

The planned workflow takes the top 20 fused candidates and returns the
top 5 reranked results.

### 5. HyDE --- Hypothetical Document Embeddings

HyDE generates a hypothetical passage related to the user's question.

The planned retrieval process:

-   Send the original question to Groq.
-   Generate a hypothetical passage of approximately 60 words.
-   Use the hypothetical passage for dense retrieval.
-   Use the original question for BM25 retrieval.
-   Combine the results using the hybrid retrieval pipeline.
-   Fall back to the original query if the HyDE call fails.

The pipeline will record the additional LLM call and its latency.

### 6. Parent-Child Retrieval

Parent-child retrieval allows the system to search smaller chunks while
returning broader contextual passages.

The planned strategy:

-   Split documents into parent chunks of approximately 600 tokens.
-   Split each parent into child chunks of approximately 200 tokens.
-   Maintain exact parent-child relationships.
-   Search child chunks.
-   Return matching parent contexts in rank order.
-   Deduplicate parent contexts.
-   Respect a configurable context token budget.

Parent chunks will be created first, and child chunks will be split
inside their respective parents to preserve correct relationships.

------------------------------------------------------------------------

## Corpus Design

The evaluation strategy uses two independent corpora.

### 1. Custom Demonstration Corpus

The custom corpus will contain approximately 25--30 Markdown documents.

It will cover topics such as:

-   Retrieval-Augmented Generation.
-   Embeddings and vector similarity.
-   BM25.
-   Chunking strategies.
-   Hybrid retrieval.
-   Reranking.
-   HyDE.
-   Parent-child retrieval.
-   Evaluation metrics.
-   LLM generation.
-   Groq integration.
-   Semantic caching.
-   RAG system architecture.

The corpus will also include exact technical identifiers and realistic
terminology to test keyword retrieval.

The evaluation dataset will contain approximately 40--60 questions
across four categories:

  Category        Purpose
  --------------- --------------------------------------------------
  Keyword         Test exact-term retrieval
  Paraphrase      Test semantic retrieval
  Multi-section   Test retrieval across multiple document sections
  Hard-negative   Test whether the system correctly abstains

Questions will be divided into approximately 40% development and 60%
test data.

### 2. Public Benchmark --- BEIR SciFact

The second corpus will use the public BEIR SciFact benchmark.

It contains approximately 5,000 scientific abstracts and around 300 test
queries with relevance judgments.

The corpus will be downloaded and cached through a dedicated script
rather than committed to Git.

Dataset licensing will be checked before redistribution or publication.

------------------------------------------------------------------------

## Evaluation Strategy

Evaluation is the central engineering objective of this project.

### Retrieval Metrics

  -----------------------------------------------------------------------
  Metric                              Purpose
  ----------------------------------- -----------------------------------
  Recall@5                            Measures whether relevant documents
                                      appear in the top five

  MRR                                 Measures the position of the first
                                      relevant result

  nDCG@5                              Measures ranking quality with
                                      relevance weighting

  p50 latency                         Measures median processing latency

  p95 latency                         Measures tail processing latency
  -----------------------------------------------------------------------

### Gold-Label Design

For the custom corpus, ground truth will use:

-   `doc_id`
-   Verbatim evidence text
-   Gold answer
-   Question category

A retrieved chunk will be considered relevant when it overlaps the
annotated evidence span.

Gold labels will not depend on generated chunk IDs, because chunk
boundaries may change as the chunking implementation evolves.

Hard-negative questions will have no supporting evidence and will test
abstention behavior.

For SciFact, relevance will be based on the benchmark's document-level
relevance judgments.

### Statistical Evaluation

The evaluation harness will include:

-   Development/test separation.
-   Seeded bootstrap confidence intervals.
-   Per-query evaluation.
-   Aggregate retrieval metrics.
-   p50 and p95 latency.
-   Explicit accounting for failed and blocked queries.

Retrieval parameters will be tuned using development data only. Final
test results will be reported without tuning against the test set.

### Retrieval Ablation

All eight retrieval variants will be evaluated against both corpora.

The final comparison will examine:

-   Recall@5.
-   MRR.
-   nDCG@5.
-   Confidence intervals.
-   p50 and p95 latency.
-   Performance across question categories.

The objective is not to assume hybrid retrieval is always better. The
experiments must establish whether hybrid retrieval and reranking
outperform the strongest individual retrieval baseline.

------------------------------------------------------------------------

## Generation and Evaluation

### Groq Generation

Groq will be used for answer generation.

Planned behavior:

-   Use retrieved context as the source of information.
-   Generate answers with source citations such as `[Source 1]`.
-   Map citations to retrieved chunks.
-   Avoid unsupported claims.
-   Return an abstention response when the answer is not present in the
    documents.

The planned generation model is:

`openai/gpt-oss-120b`

### Grounding Self-Check

An optional second LLM call will evaluate whether the generated answer
is supported by the retrieved context.

The verifier will classify answers as:

-   `GROUNDED`
-   `PARTIAL`
-   `UNSUPPORTED`

Unsupported answers will be replaced with an abstention response.

Both generator and verifier will receive the exact same context string.
This will be enforced through automated tests.

### Gemini Evaluation Judge

Gemini will independently evaluate generated answers against manually
authored gold answers.

The judge will evaluate:

-   Faithfulness.
-   Correctness.
-   Abstention behavior.

Judge results will be cached locally to avoid repeated API calls.

A sample of approximately 10 judge decisions will be manually inspected
to identify disagreements and limitations.

Generation evaluation will compare the best retrieval configuration with
and without self-check.

------------------------------------------------------------------------

## Integration with P1 --- Semantic Cache Assistant

The completed P1 Semantic Cache Assistant will be integrated into P2
through a dedicated cache adapter.

Planned position:

``` text
User Query
    |
    v
Semantic Cache
    |
    +------ Cache Hit ------> Cached Response
    |
    +------ Cache Miss -----> RAG Generation
                                  |
                                  v
                             Store Response
```

The integration will reuse the existing P1 semantic-cache logic rather
than duplicate its implementation.

The adapter will isolate cache-specific behavior from the retrieval
engine.

The integration is planned for M6, after the core retrieval and
evaluation pipeline has been implemented.

------------------------------------------------------------------------

## Project Structure

``` text
hybrid-rag-assistant/
│
├── backend/
│   ├── app/
│   │   ├── api/
│   │   │   └── routes/
│   │   │       └── rag.py
│   │   ├── core/
│   │   │   ├── interfaces.py
│   │   │   ├── chunking.py
│   │   │   ├── corpus.py
│   │   │   ├── retrieval_bm25.py
│   │   │   ├── retrieval_dense.py
│   │   │   ├── hybrid.py
│   │   │   ├── reranker.py
│   │   │   ├── hyde.py
│   │   │   ├── parent_child.py
│   │   │   ├── metrics.py
│   │   │   ├── generator.py
│   │   │   ├── selfcheck.py
│   │   │   ├── judge.py
│   │   │   ├── rag.py
│   │   │   └── cache_adapter.py
│   │   ├── schemas/
│   │   ├── services/
│   │   ├── dependencies.py
│   │   └── main.py
│   │
│   └── tests/
│
├── frontend/
│   ├── app.py
│   ├── pages/
│   │   └── 1_Retrieval_Lab.py
│   ├── components/
│   └── utils/
│       ├── theme.py
│       └── loader.py
│
├── data/
│   ├── docs/
│   └── eval/
│
├── scripts/
│   ├── download_scifact.py
│   ├── evaluate_retrieval.py
│   ├── evaluate_generation.py
│   └── plot_ablation.py
│
├── results/
│
├── docs/
│   └── architecture.md
│
├── .github/
│   └── workflows/
│       └── ci.yml
│
├── .env.example
├── .gitignore
├── Dockerfile
├── docker-compose.yml
├── LICENSE
├── pyproject.toml
├── uv.lock
└── README.md
```

This represents the intended final structure. Additional implementation
files and tests will be introduced as required by each milestone.

------------------------------------------------------------------------

## Getting Started

### Prerequisites

-   Python 3.13.3 or compatible.
-   uv.
-   Git.
-   Groq API key for generation and HyDE.
-   Gemini API key for generation evaluation.

### 1. Clone the Repository

``` powershell
git clone https://github.com/YOUR-USERNAME/hybrid-rag-assistant.git
cd hybrid-rag-assistant
```

### 2. Install Dependencies

``` powershell
uv sync
```

### 3. Activate the Virtual Environment

``` powershell
.venv\Scripts\activate
```

### 4. Configure Environment Variables

Create a local `.env` file:

``` powershell
Copy-Item .env.example .env
```

Add the required credentials to `.env`.

  Variable           Purpose
  ------------------ ---------------------------
  `GROQ_API_KEY`     Groq API authentication
  `GEMINI_API_KEY`   Gemini API authentication
  `GROQ_MODEL`       Groq generation model
  `GEMINI_MODEL`     Gemini evaluation model
  `APP_ENV`          Application environment

Never commit `.env` or actual API credentials to GitHub.

### 5. Run Tests

``` powershell
uv run pytest
```

### 6. Run Code Quality Checks

``` powershell
uv run ruff check .
```

### 7. Check Formatting

``` powershell
uv run ruff format --check .
```

### 8. Run the Streamlit Application

Once the frontend milestone is implemented:

``` powershell
uv run streamlit run frontend/app.py
```

### 9. Run the FastAPI Backend

Once the API milestone is implemented:

``` powershell
uv run uvicorn backend.app.main:app --reload
```

------------------------------------------------------------------------

## Development Roadmap

The project will be implemented in seven milestones.

### Milestone 1 --- Repository, Corpus and Chunking

**Status: IN PROGRESS**

-   [x] Initialize repository using Git.
-   [x] Configure Python 3.13.3 using uv.
-   [x] Create virtual environment.
-   [x] Establish project directory structure.
-   [x] Configure runtime dependencies.
-   [x] Configure development dependencies.
-   [x] Configure Ruff and Pytest.
-   [x] Create `.gitignore`.
-   [ ] Complete project README and configuration.
-   [ ] Set up GitHub Actions CI.
-   [ ] Create 25--30 Markdown knowledge documents.
-   [ ] Implement Markdown corpus loader.
-   [ ] Implement corpus hashing.
-   [ ] Implement heading-aware flat chunking.
-   [ ] Implement parent-child chunking.
-   [ ] Add automated chunking and corpus tests.
-   [ ] Verify all M1 acceptance criteria.

**M1 acceptance criteria:**

-   No child chunk exceeds 200 MiniLM tokens.
-   No chunk is empty.
-   Overlap is exactly 40 tokens within a section where applicable.
-   Every child has exactly one parent.
-   Parent text contains its child text.
-   Corpus hash changes when any document changes.
-   Ruff, Pytest, and CI pass.

### Milestone 2 --- Baseline Retrievers and Interfaces

**Status: NOT STARTED**

-   [ ] Implement `Chunk`, `Retriever`, and `TraceEvent` interfaces.
-   [ ] Implement BM25 retrieval.
-   [ ] Preserve technical identifiers in BM25 tokenization.
-   [ ] Implement dense MiniLM retrieval.
-   [ ] Implement dense BGE-small retrieval.
-   [ ] Implement normalized embedding storage.
-   [ ] Implement corpus-aware embedding cache invalidation.
-   [ ] Add retrieval tracing.
-   [ ] Test retrieval using exact-term and paraphrase queries.
-   [ ] Verify retrieval latency targets.
-   [ ] Test the common retriever interface using a fake retriever.

**M2 acceptance criteria:**

-   BM25 retrieves the exact chunk as the top result for an exact-term
    query.
-   Dense retrieval retrieves the expected semantic-cache document for a
    paraphrase query.
-   Both retrievers return the required top-k metadata.
-   Warm retrieval remains below the target latency on the demonstration
    corpus.
-   Embedding caches invalidate when the corpus changes.
-   Unchanged corpora reuse cached embeddings.

### Milestone 3 --- Hybrid Retrieval and Advanced Retrieval

**Status: NOT STARTED**

-   [ ] Implement Reciprocal Rank Fusion.
-   [ ] Implement FlashRank TinyBERT reranking.
-   [ ] Implement FlashRank MiniLM-L12 reranking.
-   [ ] Implement HyDE.
-   [ ] Implement HyDE failure fallback.
-   [ ] Implement parent-child context retrieval.
-   [ ] Implement parent deduplication.
-   [ ] Implement context token-budget control.
-   [ ] Implement typed `RagConfig`.
-   [ ] Implement common RAG orchestration.
-   [ ] Support all eight retrieval configurations.
-   [ ] Record stage-level latency.

**M3 acceptance criteria:**

-   RRF passes hand-calculated ranking tests.
-   Reranking changes result ordering for at least one test query.
-   HyDE performs exactly one LLM call per query.
-   HyDE falls back to the original query on failure.
-   Parent-child retrieval deduplicates parent contexts.
-   All retrieval variants are selectable through configuration.
-   Stage latency is recorded for every retrieval stage.

### Milestone 4 --- Evaluation Harness and Ablation

**Status: NOT STARTED**

-   [ ] Create 40--60 manually labelled evaluation questions.
-   [ ] Define gold evidence spans and answers.
-   [ ] Divide the dataset into development and test sets.
-   [ ] Freeze the test dataset after labelling.
-   [ ] Implement the SciFact download and caching script.
-   [ ] Implement Recall@k.
-   [ ] Implement MRR.
-   [ ] Implement nDCG@k.
-   [ ] Implement seeded bootstrap confidence intervals.
-   [ ] Implement per-query latency measurement.
-   [ ] Evaluate all eight retrieval variants.
-   [ ] Generate `results/ablation.csv`.
-   [ ] Generate `results/ablation.png`.
-   [ ] Document tuning attempts and final findings.

**M4 acceptance criteria:**

-   Metrics pass hand-calculated toy examples.
-   All eight variants are evaluated on both corpora.
-   Every variant reports retrieval metrics, confidence intervals, and
    latency.
-   Failed and blocked queries are counted rather than silently skipped.
-   One command regenerates the evaluation report and chart.
-   Test results are reported without tuning against test data.

### Milestone 5 --- Generation, Self-Check and Judge

**Status: NOT STARTED**

-   [ ] Implement Groq answer generation.
-   [ ] Implement source citations.
-   [ ] Implement document-based abstention.
-   [ ] Implement grounding self-check.
-   [ ] Test identical context input for generator and verifier.
-   [ ] Implement Gemini evaluation judge.
-   [ ] Implement judge-result caching.
-   [ ] Implement rate-limit backoff.
-   [ ] Create 8--10 abstention questions.
-   [ ] Compare generation with and without self-check.
-   [ ] Manually inspect approximately 10 judge decisions.
-   [ ] Document judge limitations.

**M5 acceptance criteria:**

-   Citations map to retrieved chunks.
-   Unsupported answers result in abstention.
-   Generator and verifier receive identical context.
-   Both generation configurations are evaluated.
-   Cached judgments can be reused without another API call.
-   Judge limitations and manual inspection results are documented.

### Milestone 6 --- Streamlit Frontend and P1 Cache Integration

**Status: NOT STARTED**

-   [ ] Build the Streamlit overview page.
-   [ ] Build the Retrieval Lab.
-   [ ] Display retrieval configuration and results.
-   [ ] Visualize ranking and reranking differences.
-   [ ] Display retrieval metrics and latency.
-   [ ] Integrate the P1 Semantic Cache Assistant.
-   [ ] Implement cache adapter.
-   [ ] Verify cache hit and miss behavior.
-   [ ] Document cache integration and its effect on generation.

### Milestone 7 --- FastAPI, Documentation and Release

**Status: NOT STARTED**

-   [ ] Implement FastAPI application.
-   [ ] Implement RAG API routes.
-   [ ] Implement request and response schemas.
-   [ ] Add API integration tests.
-   [ ] Complete architecture documentation.
-   [ ] Add Dockerfile and Docker Compose configuration.
-   [ ] Complete CI workflow.
-   [ ] Document setup and execution.
-   [ ] Verify the complete application.
-   [ ] Prepare the final project demonstration.
-   [ ] Tag the GitHub release as `v1.0.0`.

------------------------------------------------------------------------

## Engineering Principles

The following rules govern implementation and evaluation.

1.  Gold labels must be independent of generated answers.
2.  Retrieval metrics must be calculated from ground-truth labels, not
    LLM judgments.
3.  Tune retrieval parameters using development data only.
4.  Report final test results without tuning against the test set.
5.  Every retrieval variant must use the same retriever interface.
6.  Parent-child relationships must be established during chunk
    creation, not reconstructed through approximate offsets.
7.  Every retrieval stage must record its latency.
8.  Failed and blocked queries must be included in evaluation
    accounting.
9.  Every bug fix affecting evaluation results must be rerun and
    measured.
10. Do not claim performance improvements without measured evidence.
11. Keep the retrieval engine independent of the frontend.
12. Avoid introducing unnecessary orchestration frameworks into the core
    retrieval pipeline.

## Scope Boundaries

The following features are intentionally outside P2:

  Feature                        Planned Project
  ------------------------------ -----------------
  Input/output guardrails        P3
  PII detection and protection   P3
  Prompt-injection protection    P3
  Multi-step tool use            P4
  LangGraph orchestration        P4
  Multi-agent workflows          P4
  Azure-specific deployment      Not part of P2

P2 focuses on retrieval quality, evaluation, generation, and reusable
interfaces. It will use plain Python orchestration and typed
configuration.

------------------------------------------------------------------------

## Future Integration

The interfaces built in P2 are intended to support later engineering
projects.

-   **P1 --- Semantic Cache Assistant:** Reuse semantic caching before
    generation.
-   **P3 --- Guardrails:** Add input/output validation and security
    controls.
-   **P4 --- Agentic Workflows:** Expose the retriever as a
    document-search tool and integrate it into agent workflows.
-   **P5 --- Integrated AI System:** Combine retrieval, caching,
    guardrails, and agentic orchestration.

These are future integration goals, not features claimed as implemented
in P2.

------------------------------------------------------------------------

## Project Status

**Current phase:** Initial repository setup.

The project has a Python 3.13.3 environment, uv dependency management,
the agreed P1-aligned directory architecture, runtime and development
dependencies, Ruff and Pytest configuration, and an initial environment
template.

Core retrieval functionality and evaluation experiments have not yet
been implemented.

All performance claims, evaluation metrics, and benchmark comparisons
will be added only after they have been measured and verified.

------------------------------------------------------------------------

## License

License: To be finalized before public release.
