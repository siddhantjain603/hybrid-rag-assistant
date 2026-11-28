# RAG Evaluation Framework

## Why Evaluate the Entire RAG Pipeline?

A RAG system contains multiple components. A weak answer may result from poor ingestion, chunking, retrieval, context selection, or generation.

Evaluating only the final response makes it difficult to identify the source of failure.

## Evaluation Layers

### Retrieval Evaluation

Measures whether relevant passages are retrieved and ranked effectively.

Metrics include Recall@K, Precision@K, MRR, and NDCG.

### Context Evaluation

Measures whether the supplied context is relevant, sufficient, and free from excessive redundancy.

### Generation Evaluation

Measures whether the answer is correct, complete, relevant, and supported by the supplied context.

### End-to-End Evaluation

Measures the quality of the complete user experience, including latency and appropriate handling of unanswerable questions.

## Common RAG Metrics

**Faithfulness:** whether answer claims are supported by the retrieved context.

**Answer relevance:** whether the response addresses the user's question.

**Context precision:** whether retrieved passages are relevant.

**Context recall:** whether the retrieved context contains the information needed to answer.

Metric definitions vary across evaluation frameworks, so implementations should be documented.

## Evaluation Dataset

A useful dataset contains:
- User questions.
- Expected answers or answer criteria.
- Relevant source passages.
- Relevance labels.
- Unanswerable questions.
- Difficult and ambiguous examples.

The dataset should represent real application usage rather than only easy demonstration queries.

## LLM-as-a-Judge

An LLM can assess answer quality using a rubric.

Judges can be inconsistent or biased by answer length, wording, or model preferences. Automated judgments should be calibrated against human-reviewed examples.

## Error Analysis

Classify failures into categories:
- Ingestion failure.
- Chunking failure.
- Retrieval failure.
- Reranking failure.
- Context selection failure.
- Generation failure.
- Citation failure.

This helps identify which component requires improvement.

## Regression Testing

Keep a fixed evaluation dataset and rerun it after changes to chunking, embeddings, retrieval, prompts, or generation models.

Compare metrics and inspect regressions before accepting a change.

## Key Takeaway

A reliable RAG evaluation framework measures individual pipeline stages and end-to-end behavior. It should guide engineering decisions rather than merely produce a score.
