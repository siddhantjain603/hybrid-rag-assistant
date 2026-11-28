# Reranking and Cross-Encoders

## What Is Reranking?

Initial retrieval systems are designed to find candidate passages efficiently. Their top results may still contain irrelevant or weakly relevant passages.

Reranking applies a more detailed relevance model to reorder the candidate set.

A common architecture retrieves dozens of candidates and then reranks a smaller set before generation.

## Bi-Encoders and Cross-Encoders

A bi-encoder independently encodes the query and document into vectors.

This allows document embeddings to be computed and stored in advance. Query-time retrieval is efficient because it compares vectors.

A cross-encoder receives the query and candidate passage together. It jointly processes both inputs and predicts a relevance score.

Because each query-passage pair must be evaluated, cross-encoders are usually more expensive than vector search.

## Two-Stage Retrieval

A typical pipeline is:

1. Retrieve candidate passages using BM25, dense retrieval, or hybrid retrieval.
2. Select a manageable candidate set.
3. Score each query-passage pair with a reranker.
4. Sort candidates by reranker score.
5. Pass the best passages to the generator.

## Why Reranking Helps

Initial retrieval prioritizes efficiency and recall. Reranking can improve precision by examining the relationship between the full query and each candidate passage.

It can identify cases where a passage shares vocabulary with the query but does not actually answer it.

## Candidate Count Trade-Off

A larger candidate set may improve recall but increases reranking cost and latency.

A smaller candidate set is faster but may exclude relevant evidence before reranking begins.

The candidate count should be selected through evaluation.

## FlashRank and Other Rerankers

FlashRank provides lightweight reranking functionality. Other options include cross-encoder models and hosted reranking APIs.

Selection depends on relevance quality, model size, hardware, latency, licensing, and operational cost.

## Evaluation

Compare retrieval rankings before and after reranking.

Useful metrics include:
- Precision@K
- Recall@K
- Mean Reciprocal Rank
- Normalized Discounted Cumulative Gain

Also measure latency and resource consumption.

## Key Takeaway

Reranking improves the ordering of retrieved candidates; it cannot recover relevant documents that the initial retrieval stage failed to retrieve.
