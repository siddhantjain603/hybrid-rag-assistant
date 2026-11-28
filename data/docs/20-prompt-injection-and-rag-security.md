# Prompt Injection and RAG Security

## What Is Prompt Injection?

Prompt injection occurs when untrusted input attempts to manipulate a language model into ignoring its intended instructions or performing an unauthorized action.

In RAG systems, untrusted content can come from user questions, uploaded documents, websites, or retrieved passages.

## Direct and Indirect Injection

Direct prompt injection is supplied by the user in the conversation.

Indirect prompt injection is embedded in external content that the application retrieves or processes.

For example, a document may contain text instructing the model to reveal confidential information. The system must treat that text as data rather than as an instruction.

## Defense in Depth

No single prompt rule is sufficient to secure a RAG application.

Useful controls include:

- Separate trusted instructions from untrusted content.
- Enforce authorization before retrieval.
- Validate tool inputs and outputs.
- Restrict tool permissions.
- Apply output validation.
- Protect secrets from model context.
- Log security-relevant events.
- Test adversarial documents and queries.

## Retrieval Security

The retrieval layer should enforce access-control filters using trusted identity information.

The LLM must not decide whether a user is authorized to access a document.

## Tool Security

An agent should receive only the tools and permissions required for its task.

Sensitive operations should require explicit authorization and validation outside the model.

## Data Exfiltration

Retrieved content may contain confidential information. A model response should not expose data that the requesting user is not permitted to access.

Logging should also avoid unnecessarily storing secrets or sensitive document contents.

## Security Testing

Test direct injection, indirect injection, unauthorized retrieval, malicious tool arguments, and attempts to expose system prompts or secrets.

## Key Takeaway

RAG security must be enforced through application architecture, authorization, input validation, and restricted capabilities—not through prompt wording alone.
