# Conversation Memory in RAG

## Why Conversation Memory?

A conversational assistant needs to interpret follow-up questions using earlier turns.

For example:

User: "Explain dense retrieval."
Assistant: Provides an explanation.
User: "How is it different from the other approach?"

The second question is incomplete without the earlier conversation.

## Types of Memory

### Conversation Buffer

Stores the complete conversation history.

It preserves context but grows continuously and can consume a large number of tokens.

### Window Memory

Keeps only the most recent number of conversation turns.

It limits context size but may lose older information needed for a later follow-up.

### Summarized Memory

Maintains a condensed representation of earlier conversation.

It reduces token usage but can omit details or introduce summarization errors.

### Persistent Memory

Stores selected information across separate sessions.

Persistent memory requires explicit data governance, access control, retention policies, and user controls.

## Query Rewriting with History

A common RAG approach converts a follow-up question into a standalone query using conversation history.

For example:

Original follow-up: "What are its limitations?"

Rewritten query: "What are the limitations of dense retrieval?"

The rewritten query can then be passed to the retrieval pipeline.

## Memory Is Not Ground Truth

Conversation history may contain incorrect user assumptions or previous model errors.

The system should distinguish conversational context from authoritative source evidence.

## Context Management

A memory strategy should define:
- Which messages are retained.
- How older messages are summarized.
- What information is relevant to retrieval.
- How token budgets are enforced.
- Whether information persists between sessions.

## Privacy Considerations

Conversation memory can contain sensitive information. Applications should minimize unnecessary retention and enforce access and deletion policies.

## Key Takeaway

Conversation memory improves continuity, but it should be managed separately from the authoritative document corpus used for grounded retrieval.
