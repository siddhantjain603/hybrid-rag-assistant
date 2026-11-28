# Query Transformation for RAG

## What Is Query Transformation?

Query transformation modifies or expands a user's original question before retrieval. The goal is to make the query better suited to the document collection and retrieval method.

A user may ask an ambiguous, conversational, or incomplete question. A retrieval system often benefits from a more explicit query.

## Common Techniques

### Query Rewriting

An LLM or rule-based component rewrites the original question while preserving its intent.

Example:

Original: "Why is it slow?"

Rewritten: "What factors increase API response latency in the application?"

Rewriting should not introduce assumptions that were absent from the original question.

### Query Expansion

The system adds related terms, synonyms, or domain vocabulary.

For example, a query about "database throttling" may be expanded with "rate limiting", "429 errors", and "request units".

Expansion can improve recall but may introduce irrelevant terms.

### Multi-Query Retrieval

The system generates multiple alternative queries and retrieves candidates for each one.

The result lists can then be combined using a fusion method such as Reciprocal Rank Fusion.

This approach can improve coverage when one phrasing misses relevant documents.

### Query Decomposition

A complex question is divided into smaller subquestions.

For example, "Compare BM25 and dense retrieval and explain when to combine them" can be decomposed into:
- How does BM25 work?
- How does dense retrieval work?
- What are their strengths and limitations?
- When is hybrid retrieval useful?

The system retrieves evidence for each part and combines the results.

## Risks

- Rewriting may change the user's intent.
- Expansion may add noisy terms.
- Multiple queries increase retrieval cost.
- Decomposition may lose dependencies between subquestions.
- LLM-based transformation introduces latency and variability.

## Evaluation

Compare retrieval quality using the original query and transformed query.

Measure recall, precision, ranking quality, latency, and answer correctness.

## Key Takeaway

Query transformation can improve retrieval, but every transformation should preserve user intent and demonstrate measurable value.
