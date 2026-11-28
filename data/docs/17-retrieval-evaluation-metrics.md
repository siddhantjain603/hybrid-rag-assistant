# Retrieval Evaluation Metrics

## Why Evaluate Retrieval?

A retrieval system can return plausible-looking passages without returning the passages needed to answer the question.

Evaluation measures whether relevant evidence appears in the retrieved results and whether it is ranked effectively.

A labeled evaluation dataset typically contains queries and their relevant document or chunk identifiers.

## Precision at K

Precision@K measures the fraction of the top K retrieved results that are relevant.

Precision@K = Relevant results in top K / K.

High precision means fewer irrelevant passages appear near the top of the ranking.

## Recall at K

Recall@K measures the fraction of all known relevant results that appear in the top K.

Recall@K = Relevant results in top K / Total relevant results.

High recall means the retrieval system finds a large portion of the available relevant evidence.

## Mean Reciprocal Rank

Mean Reciprocal Rank (MRR) evaluates the position of the first relevant result.

For one query, reciprocal rank is 1 divided by the rank of the first relevant result.

MRR averages reciprocal ranks across all queries.

It is useful when finding one strong relevant passage near the top is important.

## Normalized Discounted Cumulative Gain

Normalized Discounted Cumulative Gain (NDCG) evaluates ranked results using graded relevance judgments.

Highly relevant results receive more gain, while results lower in the ranking receive less weight.

Normalization allows scores to be compared against an ideal ranking.

## Hit Rate

Hit Rate@K measures the proportion of queries for which at least one relevant result appears in the top K.

It is simple to interpret but does not measure how many relevant results were retrieved or how well they were ranked.

## Choosing Metrics

Different applications need different metrics.

A support assistant may prioritize finding at least one correct policy passage. A research assistant may need high recall across several relevant documents.

No single metric fully describes retrieval quality.

## Evaluation Dataset Design

A useful dataset should include:
- Common user questions.
- Paraphrased questions.
- Exact technical terms.
- Ambiguous questions.
- Questions with no answer in the corpus.
- Multiple relevant documents.
- Difficult negative examples.

Ground-truth relevance labels should be reviewed for consistency.

## Key Takeaway

Retrieval metrics provide evidence about ranking behavior. They should be combined with answer-quality evaluation and manual error analysis.
