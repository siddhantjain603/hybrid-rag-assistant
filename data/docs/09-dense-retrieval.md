# Dense Retrieval

## What Is Dense Retrieval?

Dense retrieval represents queries and documents as numerical vectors and retrieves passages based on vector similarity.

The embedding model maps text into a shared vector space. A search operation compares the query vector with document vectors and returns the nearest candidates.

## Query and Document Embeddings

The query and document representations must be compatible. In many systems, the same embedding model is used for both.

Some embedding models use separate query and document encoding instructions. These instructions must be followed consistently.

## Retrieval Workflow

1. Load and chunk the document corpus.
2. Generate an embedding for every chunk.
3. Store vectors and associated metadata.
4. Generate an embedding for the incoming query.
5. Search the vector index.
6. Return the top-ranked candidate passages.

## Similarity and Ranking

Cosine similarity, dot product, and Euclidean distance are common comparison methods.

The appropriate measure depends on the embedding model and its training assumptions. A similarity score should not automatically be interpreted as a probability of relevance.

## Strengths

- Retrieves semantically related passages.
- Can match paraphrased questions.
- Can connect related concepts that use different vocabulary.
- Works well when users express ideas differently from the source documents.

## Limitations

- Exact identifiers can be difficult to retrieve reliably.
- Similarity does not guarantee factual relevance.
- Embedding quality depends on the model and domain.
- Vector indexes require storage and maintenance.
- Model changes may require re-embedding the corpus.

## Example

A user asks, `How can I reduce the delay before an answer appears?`

A document discusses `inference latency optimization`. Dense retrieval may connect these phrases even though they share few exact words.

## Evaluation

Measure retrieval using metrics such as Recall@K, Precision@K, and Mean Reciprocal Rank. Use a labeled query set to compare embedding models and configurations.

## Key Takeaway

Dense retrieval improves semantic matching, but it should be evaluated against the actual corpus and query distribution.
