# Hybrid RAG Assistant — Architecture

## 1. Project Overview

The Hybrid RAG Assistant is a retrieval-augmented generation system designed to retrieve relevant information from a document corpus and generate grounded answers.

The project explores multiple retrieval strategies and combines them into a single pipeline. It also includes evaluation and observability components to measure retrieval quality and answer reliability.

## 2. High-Level Architecture

The planned request flow is:

1. A user submits a question through the Streamlit interface.
2. The backend receives and validates the request.
3. The retrieval pipeline prepares the query.
4. BM25 and dense retrieval independently retrieve candidate chunks.
5. Hybrid retrieval combines the candidate results.
6. A reranker improves the ordering of retrieved results.
7. Optional query expansion through HyDE can improve retrieval for difficult queries.
8. Parent-child retrieval can return a larger contextual passage when a smaller child chunk matches.
9. The generator produces an answer using the retrieved context.
10. A self-check and evaluation layer assesses answer quality.
11. The application returns the answer, supporting sources, and relevant retrieval information.

This describes the target architecture. Individual components will be implemented and tested milestone by milestone.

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

The planned retrieval layer contains:

- **BM25 retrieval:** lexical matching based on query and document terms.
- **Dense retrieval:** semantic similarity using vector embeddings.
- **Hybrid retrieval:** combines lexical and semantic candidate results.
- **Reranking:** reorders retrieved candidates using a relevance model.
- **HyDE:** optionally generates a hypothetical document to improve semantic retrieval.

### 3.4 Generation

The generator uses the retrieved passages as context for answering the user's question.

Its responsibilities include:
- Constructing the prompt with retrieved evidence.
- Generating an answer grounded in the available context.
- Keeping source information available for attribution.
- Handling cases where the retrieved evidence is insufficient.

### 3.5 Evaluation and Quality Checks

The planned evaluation layer includes:

- Retrieval metrics to measure ranking and relevance.
- Answer self-checking to identify unsupported claims.
- LLM-based judging for answer quality.
- Evaluation datasets and stored experiment results.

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
| `backend/app/core/` | Retrieval, chunking, generation, and evaluation logic |
| `backend/app/schemas/` | Request and response schemas |
| `backend/app/services/` | Application-level orchestration |
| `backend/tests/` | Automated backend tests |
| `frontend/` | Streamlit application and UI components |
| `data/docs/` | Source document corpus |
| `data/eval/` | Evaluation datasets |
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

### Planned Milestones

- Hybrid retrieval and Reciprocal Rank Fusion (RRF).
- Cross-encoder reranking.
- Query transformation and HyDE.
- Parent-context retrieval integration.
- Grounded answer generation.
- Retrieval and answer evaluation.
- FastAPI backend and Streamlit interface.
- Observability and experiment reporting.

Implementation status is updated only after the corresponding code and tests are completed.
