# Hybrid RAG Assistant

An evaluation-first Retrieval-Augmented Generation (RAG) platform
designed to investigate how retrieval strategies affect retrieval
quality, answer quality, and system latency.

The project is being built as a modular Python system. Its current
implementation includes a Markdown corpus pipeline, parent-child
chunking, BM25 lexical retrieval, dense MiniLM retrieval, a shared
retrieval interface, and a persistent embedding cache. Hybrid retrieval,
reranking, generation, and formal evaluation are planned milestones.

> **Project focus:** Build a measurable RAG system where retrieval
> improvements are demonstrated through independent evaluation rather
> than subjective examples or self-generated scores.
>
> **Engineering approach:** Controlled experiments, manually authored
> gold labels, reproducible evaluation, confidence intervals, and
> per-stage latency measurement.

------------------------------------------------------------------------

## Overview

Traditional RAG implementations often demonstrate that a system can
retrieve documents and generate answers, but do not necessarily
establish whether one retrieval strategy performs better than another.

Hybrid RAG Assistant addresses this by building a common retrieval
interface and, in later milestones, evaluating retrieval configurations
against independent ground-truth datasets.

The project has two primary objectives:

1.  **Retrieval engineering:** Implement and compare different retrieval
    strategies under a consistent interface.
2.  **Evaluation engineering:** Measure retrieval quality, generation
    quality, and latency using independent evaluation data.

The eventual application is intended to expose the retrieval pipeline
through a Streamlit interface and a FastAPI backend. Those application
layers are planned, not currently complete.

## Current Implementation

### Completed

-   Markdown corpus loading and deterministic document identifiers.
-   Corpus and content hashing.
-   Heading-aware chunking.
-   Parent-child chunk relationships.
-   Shared `ChunkStore`.
-   Shared retrieval contracts: `Retriever`, `RetrievalHit`,
    `RetrievalResult`, and `TraceEvent`.
-   Custom BM25 lexical retriever with identifier-preserving
    tokenization.
-   Dense retrieval using `sentence-transformers/all-MiniLM-L6-v2`.
-   Encoder abstraction for real and fake encoders.
-   Persistent, content-aware embedding cache.
-   Automated tests for storage, retrieval, and caching.
-   Real MiniLM integration test.
-   Retrieval smoke benchmark.
-   M3 code: RRF, FlashRank reranking, HyDE with fallback, parent-child
    context with a token budget, typed `RagConfig`, and eight retrieval
    variants. Tested with fakes; verification with real models and the
    Groq API is pending.

-   Basic answer generation with source citations and abstention.
-   Streamlit app: cited answers and a Retrieval Lab.
-   P1 semantic cache in front of generation.

### Not yet implemented

-   Formal gold-label retrieval evaluation.
-   Grounding self-check.
-   Gemini evaluation judge.
-   FastAPI endpoints.

See [Development Roadmap](#development-roadmap) for milestone status.

## How the Planned System Will Work

The target RAG workflow is:

1.  Load and process documents from the knowledge corpus.
2.  Split documents into heading-aware chunks.
3.  Maintain parent-child chunk relationships.
4.  Index documents using BM25 and dense embedding representations.
5.  Retrieve relevant chunks using a configurable retrieval strategy.
6.  Optionally apply hybrid fusion, reranking, HyDE, or parent-context
    expansion.
7.  Pass retrieved context to an LLM for answer generation.
8.  Generate answers with source citations and an abstention rule.
9.  Optionally run a grounding self-check.
10. Evaluate generated answers using an independent judge.
11. Record retrieval results, evaluation metrics, and stage-level
    latency.

Only the components listed under **Current Implementation** should be
treated as implemented.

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
-   Evaluate generated answers using an independent LLM judge.
-   Integrate the P1 Semantic Cache Assistant before generation.
-   Eventually expose the system through Streamlit and FastAPI.
-   Maintain automated tests, CI, and technical documentation.

------------------------------------------------------------------------

## Technology Stack

  ----------------------------------------------------------------------------
  Component               Technology              Current use / intended
                                                  purpose
  ----------------------- ----------------------- ----------------------------
  Language                Python 3.13             Application development

  Environment management  uv                      Dependency and environment
                                                  management

  Lexical retrieval       Custom BM25             Implemented lexical
                                                  retrieval

  Embeddings              Sentence Transformers   Dense vector representations

  Embedding model         all-MiniLM-L6-v2        Implemented dense retrieval
                                                  model

  Additional embedding    BGE-small               Planned model comparison
  model

  Vector operations       NumPy                   Embedding normalization and
                                                  similarity calculations

  Embedding cache         NumPy-based disk cache  Implemented document
                                                  embedding persistence

  Hybrid retrieval        Reciprocal Rank Fusion  Planned ranking fusion

  Reranking               FlashRank               Planned cross-encoder
                                                  reranking

  LLM provider            Groq                    Planned answer generation
                                                  and HyDE

  Generation model        openai/gpt-oss-120b     Intended generation model;
                                                  availability/configuration
                                                  must be verified when
                                                  implemented

  Evaluation judge        Google Gemini           Planned answer evaluation

  Backend                 FastAPI                 Planned RAG service API

  Frontend                Streamlit               Planned interactive
                                                  retrieval laboratory

  Data validation         Pydantic                Typed configuration and
                                                  schemas

  Document processing     pypdf                   Planned PDF support

  Configuration           python-dotenv           Environment variable
                                                  management

  Testing                 Pytest                  Automated testing

  Code quality            Ruff                    Linting and formatting

  CI                      GitHub Actions          Automated quality checks
  ----------------------------------------------------------------------------

**Implementation note:** BM25 is currently implemented directly in
`backend/app/core/bm25.py`; the retrieval code does not use the
`rank-bm25` package as its scoring engine.

**Cost philosophy:** Use local embedding and reranking models wherever
practical, and free-tier LLM APIs where suitable. Actual API
availability, rate limits, and costs will be documented during
implementation.

------------------------------------------------------------------------

## Architecture

The project follows a modular backend/frontend architecture. The current
implementation focuses on the corpus and retrieval core.

### High-Level Target Architecture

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

    X --> G[LLM Generator]
    G --> SC[Optional Self-Check]
    SC --> O[Answer with Citations]

    O --> J[Independent Evaluation Judge]
    R --> T[Pipeline Traces and Metrics]
    J --> E[Evaluation Results]
```

This diagram represents the intended system. Components are implemented
and verified milestone by milestone; it is not a claim that the complete
pipeline currently exists.

### Current Retrieval Core

``` mermaid
flowchart TD
    DOCS[Markdown Corpus] --> LOAD[Corpus Loader]
    LOAD --> CHUNK[Heading-aware Parent-Child Chunking]
    CHUNK --> STORE[ChunkStore]

    STORE --> BM25[BM25 Retriever]
    STORE --> DENSE[Dense Retriever]

    DENSE --> CACHE[Embedding Cache]
    BM25 --> RESULT[RetrievalResult]
    DENSE --> RESULT
```

BM25 and dense retrieval currently operate independently. Their results
are not yet fused.

### Backend Structure

The currently relevant implementation files include:

``` text
backend/
├── app/
│   └── core/
│       ├── interfaces.py
│       ├── corpus.py
│       ├── chunking.py
│       ├── parent_child.py
│       ├── store.py
│       ├── bm25.py
│       ├── dense.py
│       └── embedding_cache.py
└── tests/
    ├── fakes.py
    ├── test_bm25.py
    ├── test_store.py
    ├── test_embedding_cache.py
    ├── test_dense.py
    ├── test_real_corpus.py
    └── test_dense_real_model.py
```

Additional API, service, generation, and evaluation modules will be
introduced in later milestones.

### Frontend

The planned frontend structure is:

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

The frontend is intended to provide:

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

Generation evaluation will follow a separate process:

``` text
Retrieved Context
       |
       v
LLM Answer Generator
       |
       v
Generated Answer
       |
       v
Independent Evaluation Judge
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

The project intends to compare eight retrieval configurations. Only BM25
and dense MiniLM are implemented at the current milestone.

  ------------------------------------------------------------------------
                     \# Configuration    Description      Status
  --------------------- ---------------- ---------------- ----------------
                      1 BM25             Lexical          Implemented
                                         retrieval using
                                         keyword matching

                      2 Dense MiniLM     Semantic         Implemented
                                         retrieval using
                                         MiniLM
                                         embeddings

                      3 Dense BGE        Semantic         Planned
                                         retrieval using
                                         BGE-small
                                         embeddings

                      4 Hybrid RRF       BM25 and MiniLM  Planned
                                         combined using
                                         Reciprocal Rank
                                         Fusion

                      5 Hybrid +         Hybrid retrieval Planned
                        TinyBERT         followed by
                                         FlashRank
                                         TinyBERT
                                         reranking

                      6 Hybrid +         Hybrid retrieval Planned
                        MiniLM-L12       followed by
                                         FlashRank
                                         MiniLM-L12
                                         reranking

                      7 Hybrid +         Hybrid           Planned
                        Parent-Child     retrieval,
                                         reranking, and
                                         parent-context
                                         expansion

                      8 Hybrid + HyDE    Hybrid retrieval Planned
                                         with
                                         hypothetical
                                         document
                                         expansion
  ------------------------------------------------------------------------

### 1. BM25 Retrieval

BM25 provides a lexical retrieval baseline.

The current implementation supports:

-   Lowercase normalization.
-   Tokenization that preserves technical identifiers.
-   Indexing of complete compound identifiers and their components.
-   Top-k retrieval.
-   BM25 scoring with configurable `k1` and `b`.
-   Deterministic tie-breaking by chunk order.
-   Empty results when no query terms match.

The implementation is custom and is located in
`backend/app/core/bm25.py`.

### 2. Dense Retrieval

Dense retrieval uses Sentence Transformers to convert queries and
document chunks into vector representations.

**Implemented model:**

-   `sentence-transformers/all-MiniLM-L6-v2`

**Planned comparison model:**

-   BGE-small

The current implementation uses normalized embeddings and cosine
similarity. Document embeddings are cached on disk using a key derived
from the corpus content hash, model name, and document prefix.

### 3. Hybrid Retrieval

Hybrid retrieval will combine BM25 and dense retrieval using Reciprocal
Rank Fusion.

Planned workflow:

-   Retrieve the top 50 candidates from BM25.
-   Retrieve the top 50 candidates from dense search.
-   Combine rankings using RRF with `k = 60`.
-   Produce a fused candidate list.
-   Pass the top 20 candidates to the next pipeline stage.

### 4. Cross-Encoder Reranking

FlashRank will rerank candidates using two models:

-   `ms-marco-TinyBERT-L-2-v2`
-   `ms-marco-MiniLM-L-12-v2`

The planned workflow takes the top 20 fused candidates and returns the
top 5 reranked results.

### 5. HyDE --- Hypothetical Document Embeddings

HyDE generates a hypothetical passage related to the user's question.

Planned retrieval process:

-   Send the original question to an LLM.
-   Generate a hypothetical passage of approximately 60 words.
-   Use the hypothetical passage for dense retrieval.
-   Use the original question for BM25 retrieval.
-   Combine results using the hybrid retrieval pipeline.
-   Fall back to the original query if the HyDE call fails.

The pipeline will record the additional LLM call and its latency.

### 6. Parent-Child Retrieval

Parent-child retrieval allows the system to search smaller chunks while
returning broader contextual passages.

The corpus pipeline currently creates parent-child relationships.
Parent-context expansion is not yet part of the retrieval pipeline.

Planned retrieval strategy:

-   Split documents into parent chunks targeting approximately 600
    tokens.
-   Split each parent into child chunks targeting 200 tokens.
-   Maintain exact parent-child relationships.
-   Search child chunks.
-   Return matching parent contexts in rank order.
-   Deduplicate parent contexts.
-   Respect a configurable context token budget.

Parent chunks are created first, and child chunks are split inside their
respective parents to preserve correct relationships.

------------------------------------------------------------------------

## Corpus Design

The evaluation strategy is intended to use two independent corpora.

### 1. Custom Demonstration Corpus

The current Markdown corpus contains 27 documents.

It covers topics such as:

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

The corpus includes technical identifiers and realistic terminology to
test keyword retrieval.

The planned evaluation dataset will contain approximately 40--60
questions across four categories:

  Category        Purpose
  --------------- --------------------------------------------------
  Keyword         Test exact-term retrieval
  Paraphrase      Test semantic retrieval
  Multi-section   Test retrieval across multiple document sections
  Hard-negative   Test whether the system correctly abstains

Questions will be divided into development and test sets. The final
split and labels will be documented when the evaluation dataset is
created.

### 2. Public Benchmark --- BEIR SciFact

The second corpus is planned to use the public BEIR SciFact benchmark.

It contains scientific abstracts and test queries with relevance
judgments. The corpus will be downloaded and cached through a dedicated
script rather than committed to Git.

Dataset licensing will be checked before redistribution or publication.

------------------------------------------------------------------------

## Evaluation Strategy

Evaluation is a central engineering objective of this project. Formal
retrieval evaluation has not yet been implemented.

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

For the custom corpus, ground truth is intended to use:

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

The evaluation harness is planned to include:

-   Development/test separation.
-   Seeded bootstrap confidence intervals.
-   Per-query evaluation.
-   Aggregate retrieval metrics.
-   p50 and p95 latency.
-   Explicit accounting for failed and blocked queries.

Retrieval parameters will be tuned using development data only. Final
test results will be reported without tuning against the test set.

### Retrieval Ablation

All eight retrieval variants are intended to be evaluated against both
corpora.

The final comparison will examine:

-   Recall@5.
-   MRR.
-   nDCG@5.
-   Confidence intervals.
-   p50 and p95 latency.
-   Performance across question categories.

The objective is not to assume hybrid retrieval is always better.
Experiments must establish whether hybrid retrieval and reranking
outperform the strongest individual retrieval baseline.

------------------------------------------------------------------------

## Initial Retrieval Benchmark

The M2 smoke benchmark compares BM25 and dense MiniLM retrieval on the
current demonstration corpus. It is a latency and behavior smoke test,
not a formal relevance evaluation.

**Benchmark configuration:**

-   160 child chunks.
-   110 parent chunks.
-   10 fixed retrieval queries.
-   5 measured repetitions per query (50 samples per retriever).
-   Top-3 results displayed for each retriever.
-   Dense model: `sentence-transformers/all-MiniLM-L6-v2`.
-   Dense embedding dimension: 384.
-   Document embedding cache: hit.

**Observed local measurements:**

  Measurement                                 BM25      Dense
  ------------------------------------- ---------- ----------
  Index construction / initialization     36.53 ms   11.58 ms
  Query latency (p50)                      0.78 ms   48.33 ms
  Query latency (p95)                      1.67 ms   75.24 ms
  Minimum query latency                    0.42 ms   34.37 ms
  Maximum query latency                    3.51 ms   97.17 ms

Dense model warm-up took approximately 165970.54 ms. It is excluded from
the 50 measured query samples and includes lazy model loading.

**Retrieval observations:**

-   BM25 retrieved the specific Azure Cosmos DB 429 throttling example
    for the query about a request rejected with status code 429.
-   Dense retrieval returned more directly relevant material for several
    conceptual queries, including latency optimization, grounded
    generation, and weighted fusion.
-   Query 6 uses an independent paraphrase. Dense retrieval returned latency optimization and streaming material, while BM25 returned a less relevant grounded-generation passage.
-   These are qualitative top-1 observations, not formal relevance
    scores. The query set has no gold relevance labels.

BM25 had substantially lower steady-state query latency in this run. The
measured results are local observations, not universal performance
guarantees. A formal quality comparison requires a labeled evaluation
set and metrics such as Recall@5, MRR, and nDCG@5.

### Embedding Input-Length Validation

The chunking tokenizer is used for token counting and offset-based
splitting. Its warning threshold was raised to avoid a misleading
warning when tokenizing a long source section for preprocessing; this
does not change chunk boundaries or the embedding model's input limit.

A separate validation of contextual child text found:

  Measurement                                     Result
  ----------------------------------------- ------------
  MiniLM maximum sequence length              256 tokens
  Longest contextual child chunk              222 tokens
  Contextual chunks exceeding model limit              0

All 160 contextual child chunks in the measured corpus fit within the
embedding model's configured sequence-length limit.

------------------------------------------------------------------------

## Generation and Evaluation

Generation and answer evaluation are planned for a later milestone.

### LLM Generation

The intended generation provider is Groq.

Planned behavior:

-   Use retrieved context as the source of information.
-   Generate answers with source citations such as `[Source 1]`.
-   Map citations to retrieved chunks.
-   Avoid unsupported claims.
-   Return an abstention response when the answer is not present in the
    documents.

The intended generation model is `openai/gpt-oss-120b`. Model
availability and provider configuration will be verified when generation
is implemented.

### Grounding Self-Check

An optional second LLM call will evaluate whether the generated answer
is supported by the retrieved context.

The verifier is intended to classify answers as:

-   `GROUNDED`
-   `PARTIAL`
-   `UNSUPPORTED`

Unsupported answers will be replaced with an abstention response.

Both generator and verifier should receive the exact same context
string. This behavior will be enforced through automated tests.

### Independent Evaluation Judge

Google Gemini is the planned independent evaluation judge.

The judge will evaluate:

-   Faithfulness.
-   Correctness.
-   Abstention behavior.

Judge results will be cached locally to avoid repeated API calls.

A sample of judge decisions will be manually inspected to identify
disagreements and limitations. Generation evaluation will compare the
best retrieval configuration with and without self-check.

------------------------------------------------------------------------

## Integration with P1 --- Semantic Cache Assistant

The completed P1 Semantic Cache Assistant is planned for integration
into P2 through a dedicated cache adapter.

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
engine. This integration is planned for M6, after the core retrieval and
evaluation pipeline has been implemented.

------------------------------------------------------------------------

## Project Structure

The following shows the current core files alongside directories planned
for later milestones. Not every planned file exists yet.

``` text
hybrid-rag-assistant/
├── backend/
│   ├── app/
│   │   ├── core/
│   │   │   ├── interfaces.py
│   │   │   ├── corpus.py
│   │   │   ├── chunking.py
│   │   │   ├── parent_child.py
│   │   │   ├── store.py
│   │   │   ├── bm25.py
│   │   │   ├── dense.py
│   │   │   └── embedding_cache.py
│   │   ├── api/                 # Planned
│   │   ├── schemas/              # Planned
│   │   └── services/             # Planned
│   └── tests/
├── frontend/                    # Planned
├── data/
│   ├── docs/
│   └── eval/                    # Planned
├── scripts/
│   ├── smoke_bm25.py
│   └── smoke_retrieval.py
├── results/                     # Planned
├── docs/
│   ├── architecture.md
│   └── notes_m2.md
├── .github/
│   └── workflows/
├── .env.example
├── .gitignore
├── pyproject.toml
├── uv.lock
└── README.md
```

------------------------------------------------------------------------

## Getting Started

### Prerequisites

-   Python 3.13.
-   uv.
-   Git.

A Hugging Face account/token is optional for public model downloads, but
authentication can help avoid anonymous Hub rate limits. API keys for
Groq and Gemini are not needed for the current retrieval-only milestone.

### 1. Clone the Repository

``` powershell
git clone https://github.com/siddhantjain603/hybrid-rag-assistant.git
cd hybrid-rag-assistant
```

### 2. Install Dependencies

``` powershell
uv sync
```

### 3. Run the Fast Test Suite

``` powershell
uv run pytest -m "not slow" -q
```

The real-model integration test is marked `slow` because it may need to
download and load the embedding model.

### 4. Run the Real-Model Integration Test

``` powershell
uv run pytest backend\tests\test_dense_real_model.py -m slow -q -s
```

### 5. Run Code Quality Checks

``` powershell
uv run ruff check .
uv run ruff format --check .
```

### 6. Run the Retrieval Smoke Benchmark

``` powershell
uv run python -m scripts.smoke_retrieval
```

The script builds the corpus store, initializes BM25 and dense
retrieval, reports cache status, warms up the dense model, and prints
top results and latency measurements.

### 7. Environment Variables

The current retrieval milestone does not require LLM API credentials.
When generation and evaluation are implemented, environment variables
will be documented in `.env.example`.

Never commit `.env` or actual API credentials to GitHub.

### 8. Future Application Commands

Once the corresponding milestones are implemented:

``` powershell
uv run streamlit run frontend/app.py
```

``` powershell
uv run uvicorn backend.app.main:app --reload
```

------------------------------------------------------------------------

## Development Roadmap

The project is divided into seven milestones.

### Milestone 1 --- Repository, Corpus and Chunking

**Status: COMPLETE**

-   [x] Initialize repository using Git.
-   [x] Configure Python 3.13 using uv.
-   [x] Create virtual environment and project directory structure.
-   [x] Configure runtime and development dependencies.
-   [x] Configure Ruff and Pytest.
-   [x] Create `.gitignore`.
-   [x] Create the Markdown knowledge corpus.
-   [x] Implement Markdown corpus loader.
-   [x] Implement deterministic document identifiers and corpus hashing.
-   [x] Implement heading-aware flat chunking.
-   [x] Implement parent-child chunking.
-   [x] Add automated corpus and chunking tests.
-   [x] Verify M1 acceptance criteria.

### Milestone 2 --- Retrievers and Shared Interface

**Status: IMPLEMENTATION COMMITTED; PRE-M3 CORRECTIVE WORK PENDING**

-   [x] Implement shared `Retriever`, `RetrievalHit`, `RetrievalResult`,
    and `TraceEvent` interfaces.
-   [x] Implement shared `ChunkStore`.
-   [x] Implement BM25 retrieval.
-   [x] Preserve technical identifiers in BM25 tokenization.
-   [x] Implement dense MiniLM retrieval.
-   [ ] Implement and evaluate dense BGE-small retrieval.
-   [x] Implement normalized embedding storage.
-   [x] Implement content-aware embedding cache invalidation.
-   [x] Add retrieval tracing.
-   [x] Test exact-term and paraphrase queries.
-   [x] Implement fake encoder and retriever tests.
-   [x] Implement real-model integration test.
-   [x] Create retrieval smoke benchmark.
-   [x] Document architecture and benchmark observations.
-   [ ] Complete pre-M3 corrective fixes.
-   [ ] Run final repository-wide validation after corrective fixes.
-   [x] Run the slow real-model test locally before release.
-   [x] Push the initial M2 implementation commit.
-   [x] Verify GitHub Actions CI for the initial M2 commit.

**M2 acceptance criteria:**

-   Both implemented retrievers use the shared retrieval interface.
-   BM25 handles exact terminology and technical identifiers.
-   Dense retrieval supports semantic similarity.
-   Both retrievers return ranked results with metadata.
-   Embedding cache reuses unchanged document embeddings.
-   Cache invalidates when document content changes.
-   Automated tests cover storage, retrieval, and caching.
-   Benchmark reports retrieval latency and cache behavior.

### Milestone 3 --- Hybrid Retrieval and Advanced Retrieval

**Status: CODE COMPLETE; REAL-MODEL VERIFICATION PENDING**

-   [x] Implement Reciprocal Rank Fusion.
-   [x] Implement FlashRank TinyBERT reranking.
-   [x] Implement FlashRank MiniLM-L12 reranking.
-   [x] Implement HyDE.
-   [x] Implement HyDE failure fallback.
-   [x] Implement parent-child context retrieval.
-   [x] Implement parent deduplication.
-   [x] Implement context token-budget control.
-   [x] Implement typed `RagConfig`.
-   [x] Implement common RAG orchestration.
-   [x] Support all eight retrieval configurations.
-   [x] Record stage-level latency.

Try all variants (downloads models on first run; HyDE needs
`GROQ_API_KEY` in `.env`, otherwise it falls back to the question):

``` powershell
uv run python -m scripts.smoke_hybrid
```

**M3 acceptance criteria:**

-   RRF passes hand-calculated ranking tests.
-   Reranking changes result ordering for at least one test query.
-   HyDE performs one LLM call per query and falls back to the original
    query on failure.
-   Parent-child retrieval deduplicates parent contexts.
-   All retrieval variants are selectable through configuration.
-   Stage latency is recorded for every retrieval stage.

### Milestone 4 --- Evaluation Harness and Ablation

**Status: HARNESS READY; GOLD REVIEW AND REAL RUNS PENDING**

-   [ ] Create 40--60 manually labelled evaluation questions.
-   [ ] Define gold evidence spans and answers.
-   [x] Divide the dataset into development and test sets.
-   [ ] Freeze the test dataset after labelling.
-   [x] Implement the SciFact download and caching script.
-   [x] Implement Recall@k.
-   [x] Implement MRR.
-   [x] Implement nDCG@k.
-   [x] Implement seeded bootstrap confidence intervals.
-   [x] Implement per-query latency measurement.
-   [ ] Evaluate all eight retrieval variants.
-   [ ] Generate `results/ablation.csv`.
-   [ ] Generate `results/ablation.png`.
-   [ ] Document tuning attempts and final findings.

The gold set (`data/eval/gold.jsonl`) is a draft until it has been reviewed
using `docs/gold_review.md`. It defines evidence spans, not reference answers.

``` powershell
uv run python -m scripts.evaluate --corpus custom   # dev split
uv run python -m scripts.evaluate                   # dev, custom and SciFact (seeded sample of 100 SciFact dev queries)
uv run python -m scripts.evaluate --resume          # continue an interrupted run
uv run python -m scripts.evaluate --split test      # once, after freezing
```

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

-   [ ] Implement LLM answer generation.
-   [ ] Implement source citations.
-   [ ] Implement document-based abstention.
-   [ ] Implement grounding self-check.
-   [ ] Test identical context input for generator and verifier.
-   [ ] Implement independent evaluation judge.
-   [ ] Implement judge-result caching.
-   [ ] Implement rate-limit backoff.
-   [ ] Create abstention questions.
-   [ ] Compare generation with and without self-check.
-   [ ] Manually inspect judge decisions.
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

  Feature                        Planned project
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

**Current phase:** M2 --- Retrievers and Shared Interface.

M1 is complete. The initial M2 implementation has been committed and
pushed. GitHub Actions CI passed for that implementation.

M2 includes the shared retrieval interface, `ChunkStore`, BM25, dense
MiniLM retrieval, embedding cache, automated tests, real-model
integration test, and smoke benchmark.

Pre-M3 corrective fixes and the final local validation sequence remain
pending. The slow real-model integration test has passed locally.
Do not tag a release or begin M3 until the corrective fixes, final
validation, and CI verification are complete.

All performance claims and evaluation results will be reported only
after measurement and verification.

------------------------------------------------------------------------

## License

License: To be finalized before public release.
