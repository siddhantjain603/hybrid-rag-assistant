# Reciprocal Rank Fusion

## What Is Reciprocal Rank Fusion?

Reciprocal Rank Fusion (RRF) is a rank aggregation method used to combine multiple ranked result lists.

It is particularly useful when different retrieval systems produce scores that cannot be compared directly.

For example, BM25 scores and vector similarity scores may have different ranges and interpretations.

## Formula

For a candidate document d:

RRF_score(d) = sum over result lists of 1 / (k + rank(d)).

The constant k reduces the difference between contributions from high and lower ranks.

A common implementation uses k = 60, although the value is configurable.

## Example

Suppose two retrievers return:

BM25:
- A at rank 1
- B at rank 2
- C at rank 3

Dense retrieval:
- B at rank 1
- C at rank 2
- D at rank 3

With k = 60:

A receives 1/61.
B receives 1/62 + 1/61.
C receives 1/63 + 1/62.
D receives 1/63.

B receives the highest combined score because it ranks highly in both lists.

## Why Rank-Based Fusion?

RRF avoids directly adding scores from different retrieval models.

It uses relative positions instead of requiring score normalization.

This makes it simple to combine heterogeneous retrieval systems.

## Implementation Considerations

- Use stable document or chunk identifiers.
- Deduplicate candidates across result lists.
- Handle missing candidates correctly.
- Preserve source metadata.
- Make the smoothing constant configurable.
- Define deterministic tie-breaking behavior.

## Limitations

RRF ignores the magnitude of score differences within each retriever. A candidate ranked first by a tiny margin receives the same rank contribution as one ranked first by a large margin.

It also depends on the quality and candidate depth of each input ranking.

## Evaluation

Compare RRF against weighted score fusion using the same retrieval candidates and labeled queries.

Measure ranking quality and inspect queries where the fusion method changes the top results.

## Key Takeaway

RRF is a practical baseline for hybrid retrieval because it combines rankings without requiring raw score calibration.
