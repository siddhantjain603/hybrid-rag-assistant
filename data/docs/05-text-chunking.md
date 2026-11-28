# Text Chunking Strategies

## What Is Chunking?

Chunking divides a large document into smaller passages that can be independently indexed and retrieved.

Embedding an entire book or policy manual as one vector often produces a representation that is too broad. Smaller passages allow retrieval to identify more focused evidence.

## Fixed-Size Chunking

Fixed-size chunking splits text according to a token budget.

For example, a document can be divided into chunks of 200 tokens with an overlap of 40 tokens.

Advantages:
- Simple to implement.
- Predictable chunk sizes.
- Easy to evaluate and configure.

Limitations:
- Can split sentences or ideas.
- Does not understand document structure.
- May separate a heading from its explanation.

## Overlapping Chunks

Overlap repeats a portion of one chunk in the next chunk.

If a chunk contains tokens 1 through 200 and the overlap is 40 tokens, the next chunk begins around token 161.

Overlap reduces the chance that information near a boundary becomes unavailable as a complete passage. However, excessive overlap creates redundant vectors and increases storage and retrieval costs.

## Structure-Aware Chunking

Structure-aware chunking uses document boundaries such as:

- Markdown headings
- Paragraphs
- Sections
- Tables
- Lists

It attempts to preserve semantic units rather than cutting text at arbitrary positions.

A practical implementation can split by headings first and then apply token limits within each section.

## Parent-Child Chunking

Parent-child chunking creates larger parent passages and smaller child passages.

The retrieval system searches child chunks but can return the associated parent passage as additional context.

For example:
- Parent target: 600 tokens.
- Child target: 200 tokens.
- Child overlap: 40 tokens.

This separates retrieval precision from generation context size.

Every child must have a valid parent reference, and the child text must be contained in that parent.

## Choosing Chunk Size

Small chunks can improve retrieval precision but may lack enough context to explain a concept.

Large chunks preserve more context but can dilute semantic relevance and consume more of the model's context window.

Chunk size should be evaluated using representative queries rather than selected through intuition alone.

## Evaluation

Measure:
- Token limits
- Empty chunks
- Boundary overlap
- Parent-child integrity
- Retrieval relevance
- Answer quality

## Key Takeaway

There is no universally optimal chunk size. Chunking is an architectural choice that should be measured against the corpus, retrieval method, and downstream generation task.
