# Parent-Child Retrieval

## What Is Parent-Child Retrieval?

Parent-child retrieval stores information at two levels of granularity.

A larger parent chunk preserves broader context. Smaller child chunks provide more focused retrieval units.

The system searches child chunks and uses their parent relationships to recover additional context.

## Why Use Two Levels?

Small chunks can improve retrieval precision because each vector represents a narrower concept.

However, a small chunk may omit definitions, qualifications, or surrounding explanations needed to answer a question.

Large chunks preserve context but may contain unrelated material.

Parent-child retrieval attempts to balance these competing requirements.

## Indexing Workflow

1. Load and normalize a document.
2. Split it into parent chunks.
3. Split each parent into child chunks.
4. Assign stable identifiers to parents and children.
5. Store child text and embeddings in the retrieval index.
6. Preserve parent text and metadata for context expansion.

## Query Workflow

1. Embed or otherwise process the user query.
2. Retrieve relevant child chunks.
3. Identify the parent IDs associated with the retrieved children.
4. Fetch the corresponding parent chunks.
5. Deduplicate parent passages.
6. Supply selected parent context to the generator.

## Data Relationships

A child should reference exactly one existing parent.

Useful fields include:
- doc_id
- chunk_id
- parent_id
- source
- heading_path
- text
- token_count

Parent and child metadata should remain consistent where they describe the same source and section.

## Important Invariants

- No child should reference a missing parent.
- A child should belong to only one parent.
- Child text should be contained in its parent text.
- Chunk IDs should be unique.
- Token limits should be enforced independently.
- Parent retrieval should not expose unauthorized content.

## Trade-Offs

Parent-child retrieval can improve context availability but may increase storage, lookup operations, and the amount of text sent to the LLM.

If several retrieved children share the same parent, the system should avoid repeatedly adding identical parent text to the prompt.

## Evaluation

Compare flat retrieval and parent-child retrieval using the same evaluation queries.

Measure retrieval relevance, answer quality, context size, latency, and duplication.

## Key Takeaway

Parent-child retrieval separates the granularity used for matching from the granularity used for generation context.
