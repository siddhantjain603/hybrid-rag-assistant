# Grounded Generation in RAG

## What Is Grounded Generation?

Grounded generation means producing an answer based on evidence supplied to the language model.

In a RAG system, retrieved passages provide the evidence used to answer the user's question.

The goal is not merely to produce a fluent answer. The answer should be supported by the available source material.

## Prompt Structure

A generation prompt commonly contains:
- System instructions.
- User question.
- Retrieved passages.
- Rules for handling insufficient evidence.
- Output and citation requirements.

Retrieved passages should be clearly separated from trusted instructions.

## Evidence-Based Answers

The model should distinguish between:
- Information explicitly stated in the sources.
- Reasonable interpretations of the sources.
- Information not available in the sources.

If the evidence does not answer the question, the system should say so rather than inventing a response.

## Context Selection

More retrieved context does not always improve answer quality.

Irrelevant passages can distract the model, increase token usage, and introduce contradictory information.

Context selection should prioritize relevance, coverage, and source quality.

## Citation and Attribution

A generated answer can include source references that identify the retrieved documents or passages supporting its claims.

Citation correctness requires more than attaching a source name. The cited passage should actually support the associated statement.

## Limitations

Grounding reduces unsupported generation but does not guarantee correctness.

The model may misinterpret evidence, combine unrelated statements, or ignore relevant passages.

Retrieval errors also propagate into generation.

## Evaluation

Evaluate factual correctness, evidence support, citation accuracy, completeness, and appropriate abstention when evidence is missing.

## Key Takeaway

A grounded answer must be traceable to relevant evidence. Fluency alone is not a measure of correctness.
