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

The benchmark compares BM25 and dense MiniLM retrieval using:
- 160 child chunks.
- 110 parent chunks.
- 10 fixed retrieval queries.
- Top-3 results for each retriever.
- 5 measured repetitions per query.
- 50 latency samples per retriever.
- One warm-up query per retriever, excluded from measured samples.

### 4.1 Corpus and Index Information

| Measurement | Result |
|---|---:|
| Child chunks | 160 |
| Parent chunks | 110 |
| Corpus hash prefix | `a34ce39711f8` |
| Content hash prefix | `c96d98b7a8b5` |
| BM25 index construction | 36.53 ms |
| Dense index initialization | 11.58 ms |
| Dense embedding dimension | 384 |
| Dense cache status | HIT |
| Dense model warm-up | 165970.54 ms |

### 4.2 Query Latency

| Measurement | BM25 | Dense |
|---|---:|---:|
| Samples | 50 | 50 |
| Median (p50) | 0.78 ms | 48.33 ms |
| p95 | 1.67 ms | 75.24 ms |
| Minimum | 0.42 ms | 34.37 ms |
| Maximum | 3.51 ms | 97.17 ms |

The warm-up measurement is excluded from the latency statistics. It includes lazy model loading and is not representative of steady-state retrieval latency.

In this local run, BM25 had substantially lower query latency. Dense retrieval incurred embedding inference cost for every query.

### 4.3 Retrieval Behavior: Where Each Retriever Helped

The following examples compare the first-ranked results from the same queries. These are qualitative observations, not labeled relevance scores.

#### BM25: Stronger Exact-Term Matching

| Query | BM25 top-1 | Dense top-1 | Observation |
|---|---|---|---|
| A database request is being rejected with status code 429 because too many requests are being sent. What should I search for? | `08-bm25-and-lexical-retrieval.md` — BM25 Parameters / practical example mentioning Azure Cosmos DB 429 throttling | `26-api-design-for-rag.md` — Request and Response Schemas | BM25 retrieved the specific throttling example. Dense returned generic API schema material. |

This illustrates why lexical retrieval is useful for technical error codes, identifiers, product names, and terminology.

#### Dense: Stronger Semantic Matching in These Examples

| Query | BM25 top-1 | Dense top-1 | Observation |
|---|---|---|---|
| How can I find advice about making a slow AI response arrive sooner? | `24-rag-observability-and-tracing.md` — Why Observability? | `25-rag-latency-and-performance.md` — Understanding Latency | Dense retrieved material more directly related to latency optimization. |
| Why can a result that sounds related to a question still contain evidence that does not answer it? | `14-hyde.md` — Workflow | `18-grounded-generation.md` — What Is Grounded Generation? | Dense retrieved evidence about grounding and relevance rather than a general HyDE workflow. |
| Two search methods return overlapping results, but their scores use different scales. How can their result lists be merged without counting the same passage twice? | `10-hybrid-retrieval.md` — Basic Architecture | `10-hybrid-retrieval.md` — Weighted Fusion | Dense retrieved the more specific section about combining scores from different retrieval methods. |

These examples show that dense retrieval can find conceptually related passages even when the query and source use different wording.

### 4.4 Limitations and Interpretation

- BM25 performs well when queries contain distinctive terms, identifiers, error codes, or exact technical vocabulary.
- Dense retrieval can help when queries express concepts using different wording from the source.
- Semantic similarity does not guarantee factual relevance.
- Query 6 used a replacement paraphrase. Dense retrieval returned latency optimization and streaming material; BM25 returned a less relevant grounded-generation passage.
- The query set is small and manually written. No gold relevance labels or formal ranking metrics were used.
- These results do not establish that either retriever is universally more relevant.
- The latency measurements are local observations and depend on hardware, model loading, cache state, and runtime conditions.

A formal comparison requires an independent labeled evaluation set and metrics such as Recall@5, MRR, and nDCG@5.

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
- [x] Initial M2 implementation committed and pushed.
- [x] GitHub Actions CI passed for the initial M2 commit.
- [x] Slow real-model integration test passed locally.
- [ ] Final repository-wide validation after corrective fixes.
- [ ] CI verification for the corrective-fix commit.
