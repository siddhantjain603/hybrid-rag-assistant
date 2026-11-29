@'
# M2 — Retrievers and Shared Interface

## 1. Objective

Implement independent lexical and dense retrievers behind a shared interface. Establish a common chunk store, persistent embedding cache, automated tests, and a reproducible retrieval smoke benchmark.

## 2. Implemented Components

### 2.1 Shared Retrieval Interface

Location: `backend/app/core/interfaces.py`

Defines:
- `RetrievalHit`: retrieved chunk identifier, document identifier, score, rank, and retrieval stage.
- `TraceEvent`: stage status, latency, and additional details.
- `RetrievalResult`: retrieval hits and trace events.
- `Retriever`: protocol defining the common retrieval interface.

Input validation is shared across retrievers.

### 2.2 Chunk Store

Location: `backend/app/core/store.py`

Responsibilities:
- Stores child chunks in deterministic order.
- Provides chunk lookup by ID.
- Preserves child-to-parent relationships.
- Exposes contextual text for retrieval.
- Computes a content hash for cache invalidation.
- Provides a shared data structure to both retrievers.

### 2.3 BM25 Retriever

Location: `backend/app/core/bm25.py`

Implementation details:
- Uses an inverted index and precomputed term frequencies.
- Implements BM25 scoring with configurable `k1` and `b`.
- Preserves identifiers such as `all-MiniLM-L6-v2` during tokenization while also indexing their components.
- Returns no results when the query has no matching terms.
- Uses deterministic chunk ordering to break score ties.

### 2.4 Dense Retriever

Location: `backend/app/core/dense.py`

Implementation details:
- Uses Sentence Transformers.
- Default model: `sentence-transformers/all-MiniLM-L6-v2`.
- Embeds contextual chunk text, including heading information.
- Normalizes document and query embeddings.
- Uses cosine similarity through the dot product of normalized vectors.
- Supports an `Encoder` protocol for alternative models and test doubles.
- Loads the real embedding model lazily.

The encoder abstraction makes it possible to test retrieval behavior without loading a real embedding model.

### 2.5 Embedding Cache

Location: `backend/app/core/embedding_cache.py`

Cache key inputs:
- Store content hash.
- Embedding model name.
- Document prefix.

The cache:
- Persists document embeddings on disk.
- Validates cached chunk IDs, dimensions, and finite values.
- Uses atomic writes.
- Rebuilds embeddings when the cache is missing, invalid, or stale.

The query prefix is intentionally excluded because it does not change document embeddings.

Cache files are stored under `.cache/embeddings` and must not be committed to Git.

## 3. Tokenizer and Model-Length Validation

The chunking tokenizer initially emitted a warning when processing a Markdown section longer than its default 512-token warning threshold.

The tokenizer is used for token counting and offset-based splitting, not for embedding the entire section.

Its `model_max_length` was set to `1_000_000` to prevent a misleading warning during this preprocessing operation. This does not change chunk boundaries or disable truncation in the embedding model.

A separate validation confirmed:

| Measurement | Result |
|---|---:|
| MiniLM maximum sequence length | 256 tokens |
| Longest contextual child chunk | 222 tokens |
| Contextual chunks exceeding model limit | 0 |

Therefore, all 160 contextual child chunks fit within the embedding model's configured sequence-length limit.

## 4. Benchmark Results

Benchmark script: `scripts/smoke_retrieval.py`

The benchmark uses:
- 160 child chunks.
- 110 parent chunks.
- 10 fixed retrieval queries.
- Top-3 results for each retriever.
- Per-query latency measurements.

### 4.1 Corpus and Index Information

| Measurement | Result |
|---|---:|
| Child chunks | 160 |
| Parent chunks | 110 |
| Corpus hash prefix | `a34ce39711f8` |
| Content hash prefix | `c96d98b7a8b5` |
| BM25 index initialization | 21.97 ms |
| Dense initialization with cache hit | 13.13 ms |
| Dense embedding dimension | 384 |
| Dense cache status | HIT |

### 4.2 Query Latency

| Measurement | BM25 | Dense |
|---|---:|---:|
| Median (p50) | 1.69 ms | 58.65 ms |
| p95 | 1.89 ms | 85.24 ms |
| Minimum | 1.10 ms | 44.70 ms |
| Maximum | 1.92 ms | 88.51 ms |

Dense model warm-up took approximately 2196.29 ms in this run.

### 4.3 Observations

- BM25 is effective when queries contain exact terminology, keywords, or identifiers.
- Dense retrieval can improve results when queries use semantic paraphrases.
- Semantic similarity does not guarantee factual relevance.
- The first dense query can be significantly slower if the model has not yet been loaded.
- Warm-up should be performed before measuring steady-state query latency.
- Cached document embeddings reduce subsequent initialization work.

These measurements are from one local run and are not universal performance guarantees.

## 5. Automated Testing

Test coverage includes:
- Shared interface validation.
- Chunk store ordering and lookup.
- Parent-child relationships.
- Content hash stability and invalidation.
- BM25 scoring and ranking behavior.
- Identifier-preserving tokenization.
- Embedding cache creation, validation, and invalidation.
- Dense retrieval using a fake encoder.
- Real corpus integration.
- Real MiniLM model integration.

The real-model test is marked `slow` because it may need to download and load the embedding model.

## 6. Known Limitations

- BM25 and dense retrieval are currently independent; their results are not combined.
- There is no Reciprocal Rank Fusion implementation yet.
- There is no cross-encoder reranking.
- There is no HyDE or query transformation.
- Parent-child relationships are stored, but parent-context expansion is not yet integrated into the retrieval pipeline.
- Benchmark results use a small fixed query set and are not a substitute for a relevance-labeled evaluation dataset.
- Dense retrieval quality has not yet been evaluated using formal ranking metrics.

## 7. M2 Completion Criteria

- [x] Shared retrieval interface.
- [x] Shared chunk store.
- [x] BM25 retriever.
- [x] Dense retriever.
- [x] Encoder abstraction.
- [x] Persistent embedding cache.
- [x] Fake encoder tests.
- [x] Real-model integration test.
- [x] Retrieval smoke benchmark.
- [x] Tokenizer and embedding input-length validation.
- [ ] Final repository-wide validation.
- [ ] CI verification.
- [ ] Commit and push M2.

'@ | Set-Content docs\notes_m2.md -Encoding utf8