# Metadata Filtering and Access Control in RAG

## What Is Metadata Filtering?

Metadata filtering restricts retrieval to documents that satisfy structured conditions.

Instead of searching the entire corpus, a query can be limited by attributes such as:
- Department
- Document type
- Product
- Version
- Publication date
- Region
- Access permissions

## Why Filtering Matters

A company knowledge base may contain policies for multiple departments or regions.

A query about leave entitlement should not retrieve an unrelated policy belonging to another region.

Filtering can improve relevance and reduce the number of candidates considered by the retrieval system.

## Pre-Filtering and Post-Filtering

### Pre-Filtering

Metadata conditions are applied before or during vector search.

Only eligible records are considered for nearest-neighbor retrieval.

### Post-Filtering

The retrieval system first obtains candidates and then removes records that do not satisfy the metadata conditions.

Post-filtering can result in fewer than the requested number of usable candidates.

The behavior and performance depend on the vector database and index implementation.

## Access Control

Access control is more than a relevance feature.

If documents have different permissions, the application must ensure that users can retrieve only authorized content.

Permissions should be checked using trusted identity and authorization information.

An LLM prompt is not an access-control mechanism.

## Multi-Tenant Retrieval

In a multi-tenant system, each organization or customer may have isolated data.

Tenant identifiers should be enforced in retrieval filters and validated server-side.

A user must not be able to override the tenant filter simply by including another tenant identifier in a request.

## Metadata Quality

Filters are only reliable when metadata is consistently populated.

Missing, incorrect, or stale metadata can cause relevant documents to be excluded or unauthorized documents to become visible.

## Evaluation

Test:
- Correct filtering behavior.
- Empty-result behavior.
- Permission boundaries.
- Tenant isolation.
- Retrieval quality after filtering.
- Performance at different filter selectivities.

## Key Takeaway

Metadata filtering improves retrieval precision, while access-control enforcement protects data boundaries. These concerns must be designed explicitly and tested independently.
