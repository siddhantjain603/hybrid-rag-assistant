# Embeddings and Vector Search

## What Are Embeddings?

An embedding is a numerical representation of an input such as text, an image, or another data type.

Text embedding models map passages into vectors in a multidimensional space. The resulting vectors are designed to encode useful semantic relationships.

Texts with related meanings may have vectors that are close under a chosen similarity measure.

## Embedding Pipeline

A basic document embedding workflow is:

1. Split documents into chunks.
2. Send each chunk to an embedding model.
3. Receive a numerical vector.
4. Store the vector with its text and metadata.
5. Embed incoming queries using a compatible model.
6. Search for vectors similar to the query vector.

## Similarity Measures

Common vector similarity measures include:

**Cosine similarity**

Measures the cosine of the angle between two vectors. It focuses on vector direction rather than magnitude.

**Dot product**

Multiplies corresponding dimensions and sums the results. Its behavior can depend on vector magnitude.

**Euclidean distance**

Measures straight-line distance between two points in vector space.

The correct measure depends on the embedding model and how its vectors are trained or normalized.

## Vector Indexes

A vector database or vector index supports efficient nearest-neighbor search.

Exact search compares the query against every stored vector. This can become expensive for large collections.

Approximate nearest-neighbor methods trade some search accuracy for lower latency and resource usage.

Examples include graph-based and quantization-based indexing approaches.

## Metadata Filtering

Vector retrieval can be combined with metadata filters.

For example, a query may search only documents belonging to a particular department, document version, or access-control scope.

Access-control filtering must be enforced by the application and should not rely on the LLM to decide which documents a user may see.

## Important Considerations

- Query and document vectors must use compatible embedding spaces.
- Changing embedding models generally requires re-embedding the corpus.
- Vector similarity is not the same as factual correctness.
- Poor chunking can weaken embedding quality.
- Similarity thresholds require empirical calibration.

## Practical Example

A support assistant embeds product documentation. When a user asks how to reset a device, the system embeds the query and retrieves passages whose vectors are semantically close to the question.

## Key Takeaway

Embeddings enable semantic retrieval, but vector similarity alone does not guarantee that a passage answers the user's question.
