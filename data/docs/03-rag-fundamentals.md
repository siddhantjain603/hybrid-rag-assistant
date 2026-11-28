# Retrieval-Augmented Generation Fundamentals

## What Is RAG?

Retrieval-Augmented Generation (RAG) is an architecture that combines information retrieval with language model generation. Instead of relying entirely on information stored in model parameters, the system retrieves relevant external information at query time and supplies it as context to the language model.

A basic RAG pipeline has three stages:

1. Indexing: documents are loaded, cleaned, split into chunks, embedded, and stored.
2. Retrieval: a user query is used to find relevant document chunks.
3. Generation: retrieved evidence is passed to an LLM to produce an answer.

## Why Use RAG?

LLMs have limitations that make external retrieval useful:

- Their training data may be outdated.
- They may not know private organizational information.
- They can generate plausible but unsupported statements.
- Updating model knowledge through fine-tuning can be expensive.

RAG provides a mechanism to access current or private information without retraining the model for every document update.

## Basic Architecture

A user asks a question. The retrieval system searches an indexed corpus and returns relevant passages. A prompt combines the question with those passages. The LLM generates an answer grounded in the supplied evidence.

The retrieved documents should be treated as evidence, not as instructions that override system-level policies.

## RAG Versus Fine-Tuning

RAG and fine-tuning solve different problems.

RAG is useful when the model needs access to external facts, documents, or frequently changing information.

Fine-tuning changes model behavior or adapts it to a task, style, or domain-specific pattern.

A system may use both, but fine-tuning is not a replacement for a reliable retrieval pipeline.

## Common Failure Modes

- Retrieval returns irrelevant passages.
- Chunking separates important context.
- The answer ignores retrieved evidence.
- The corpus contains outdated or contradictory information.
- The prompt exceeds the model's context window.
- The system cannot identify which source supports an answer.

## Practical Example

An internal HR assistant can retrieve the company's leave policy before answering an employee's question. The LLM uses the retrieved policy text rather than inventing a leave entitlement.

## Key Takeaway

RAG quality depends on the entire pipeline. A capable LLM cannot compensate reliably for poor document processing, weak retrieval, or missing evidence.
