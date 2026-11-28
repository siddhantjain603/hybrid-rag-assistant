# Caching in RAG Systems

## Why Caching?

RAG pipelines can repeatedly perform expensive operations for identical or similar requests.

Caching stores reusable results so that subsequent requests can avoid repeating some computation.

Potential benefits include lower latency, reduced API usage, and lower infrastructure cost.

## Common Cache Layers

### Query Cache

Stores results associated with a query.

A repeated query can reuse a previous response or retrieval result if the underlying data and configuration have not changed.

### Embedding Cache

Stores embeddings for previously processed text.

This avoids repeatedly calling an embedding model for identical inputs.

### Retrieval Cache

Stores ranked retrieval results for a query and a particular index state.

It can reduce repeated search work but must be invalidated when relevant documents or retrieval settings change.

### Response Cache

Stores generated answers for repeated questions.

This requires careful handling because two users may have different permissions or conversation contexts.

## Cache Keys

A cache key should represent every input that affects the cached result.

For example, an embedding cache key may include:
- Normalized text.
- Embedding model identifier.
- Model version.
- Relevant encoding configuration.

A response cache may additionally depend on user permissions, retrieved corpus version, prompt version, and generation configuration.

## Cache Invalidation

Cached information can become stale when documents, embeddings, prompts, or permissions change.

Strategies include:
- Time-to-live expiration.
- Version-based keys.
- Explicit invalidation.
- Content-hash-based invalidation.

## Risks

- Serving outdated answers.
- Returning another user's cached data.
- Ignoring document permission changes.
- Cache stampedes when many requests miss simultaneously.
- Increased memory and storage usage.

## Evaluation

Measure hit rate, latency reduction, storage usage, invalidation correctness, and stale-result incidents.

## Key Takeaway

Caching can improve performance, but correctness and access isolation must be preserved.
