# BM25 and Lexical Retrieval

## What Is Lexical Retrieval?

Lexical retrieval finds documents by matching terms in a query against terms in indexed documents. It is useful when exact words, identifiers, product names, error codes, or technical terminology matter.

Unlike dense retrieval, lexical retrieval does not primarily rely on semantic similarity between embedding vectors.

## BM25

BM25 is a ranking function commonly used by search engines. It estimates how relevant a document is to a query using term frequency, inverse document frequency, and document-length normalization.

Its score depends on three main ideas:

- Term frequency: how often a query term appears in a document.
- Inverse document frequency: how rare and informative the term is across the corpus.
- Document length: longer documents should not automatically score higher just because they contain more terms.

## BM25 Parameters

The parameter k1 controls term-frequency saturation. Increasing it changes how strongly repeated occurrences influence the score.

The parameter b controls document-length normalization. A value of zero removes length normalization, while a value of one applies full normalization based on document length.

These parameters should be tuned against representative queries.

## Inverted Index

An inverted index maps each term to the documents or passages containing it.

Instead of scanning every document for every query, the retrieval system can efficiently identify candidates associated with query terms.

## Strengths

- Strong exact-term matching.
- No embedding model required.
- Relatively inexpensive to operate.
- Effective for identifiers, names, and rare technical terms.

## Limitations

- Synonyms may not match.
- Paraphrased questions can retrieve poorly.
- Meaning depends heavily on vocabulary overlap.
- Tokenization and text normalization affect results.

## Practical Example

A query for `Azure Cosmos DB 429 throttling` may benefit from BM25 because the exact service name, status code, and technical term are important.

## Key Takeaway

BM25 is a strong lexical baseline. It is especially useful when exact terminology matters, but it does not understand meaning in the same way as dense retrieval.
