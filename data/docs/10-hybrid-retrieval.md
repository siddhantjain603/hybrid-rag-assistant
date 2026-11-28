# Hybrid Retrieval

## Why Hybrid Retrieval?

Lexical and dense retrieval solve different problems.

BM25 is effective at matching exact terms, identifiers, and rare vocabulary. Dense retrieval is effective at matching related meanings and paraphrases.

Hybrid retrieval combines their candidate results to improve coverage.

## Basic Architecture

A hybrid retrieval pipeline performs two searches for the same user query:

1. BM25 retrieves lexical candidates.
2. Dense retrieval retrieves semantic candidates.
3. A fusion method combines both result lists.
4. The system returns a unified ranked list.

The two retrievers may return different passages. Combining their results can reduce dependence on a single retrieval strategy.

## Score Normalization

BM25 and vector similarity scores are not necessarily on comparable scales.

Adding raw scores directly can cause one retriever to dominate simply because its score values are numerically larger.

Possible approaches include:
- Score normalization.
- Weighted score combination.
- Rank-based fusion.

## Weighted Fusion

A weighted combination can be represented as:

Combined score = alpha × lexical score + (1 - alpha) × dense score.

The value of alpha controls the relative influence of each retriever.

This approach requires careful score calibration. It should not assume that the two raw scores are directly comparable.

## Reciprocal Rank Fusion

Reciprocal Rank Fusion (RRF) combines rankings rather than raw scores.

For a document d:

RRF(d) = sum over retrievers of 1 / (k + rank(d)).

Here, k is a smoothing constant and rank(d) is the document's position in a retriever's result list.

RRF is useful when retrieval systems produce scores with different meanings or scales.

## Deduplication

The same chunk may appear in both result lists. A fusion layer should identify duplicate chunk IDs and combine their ranking contributions rather than returning duplicate passages.

## Evaluation

Compare:
- BM25 alone.
- Dense retrieval alone.
- Hybrid retrieval.
- Different fusion strategies.
- Different candidate counts.

Use the same evaluation dataset and query set for fair comparisons.

## Key Takeaway

Hybrid retrieval can improve retrieval coverage, but its benefit must be measured. Combining two weak retrievers does not automatically produce a strong retrieval system.
