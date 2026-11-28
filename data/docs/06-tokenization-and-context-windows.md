# Tokenization and Context Windows

## What Is a Token?

A token is a unit used by a language model tokenizer. It may represent a complete word, part of a word, punctuation, or whitespace-related text.

Tokens are not equivalent to words or characters. A short technical term may be represented by several subword tokens, while common words may use a single token.

## Why Token Counts Matter

Token counts influence:
- Model context-window usage
- Prompt construction
- Chunk-size limits
- API cost
- Latency
- Maximum generation length

A prompt must fit within the model's context window, including instructions, conversation history, retrieved evidence, and reserved output tokens.

## Tokenizer Differences

Different models can use different tokenization schemes. A chunk containing 200 tokens under one tokenizer may contain a different number of tokens under another.

When a retrieval system uses one embedding model and a separate generation model, each model may require independent token-budget checks.

## Context Window Budgeting

A simplified context budget is:

Available input tokens = Context window - Reserved output tokens.

The input budget must accommodate:
- System instructions
- User question
- Conversation history
- Retrieved passages
- Formatting and citation instructions

Retrieving more documents is not automatically better. Irrelevant passages consume context and can distract the model.

## Subword Boundaries

Some tokenizers represent words using multiple subword tokens. A token may be marked as a continuation piece.

Decoding an arbitrary slice of token IDs can therefore produce text fragments that look unusual or do not occur exactly in the original source.

When exact source preservation matters, character offsets from tokenizer output can be used to extract text from the original document.

## Truncation Risks

If input exceeds a model's context limit, content may be rejected or truncated depending on the API and implementation.

Truncation can remove important evidence or instructions. Applications should calculate budgets explicitly and avoid relying on silent truncation.

## Practical Example

Suppose a model has an input context budget of 8,000 tokens. The system reserves 1,000 tokens for instructions and question handling, 2,000 for output and safety margin, and the remainder for retrieved passages and history.

The exact allocation depends on the model and application.

## Key Takeaway

Token budgets should be measured with the tokenizer relevant to each model. Word counts are only rough estimates.
