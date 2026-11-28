# Prompt Engineering for RAG

## Role of the Prompt

A RAG prompt defines how a language model should use retrieved evidence to answer a question.

It should establish the task, describe the available context, specify evidence-handling rules, and define the expected response format.

## Separating Instructions from Evidence

Trusted system instructions should be separated from user input and retrieved documents.

Retrieved text is untrusted data. A document may contain text that looks like instructions, but that text must not override the application's trusted policies.

## Evidence Constraints

Useful prompt rules include:
- Answer using the supplied evidence.
- Do not invent missing facts.
- State when the context is insufficient.
- Preserve important qualifications and exceptions.
- Cite supporting sources when required.

## Context Formatting

Each retrieved passage should have a clear identifier and source label.

For example:

Source: policy-handbook.md
Passage ID: chunk-104
Content: ...

This structure helps the model distinguish individual sources and supports attribution.

## Output Schemas

Structured output can make responses easier to validate and consume.

A response schema may contain:
- answer
- citations
- confidence or evidence status

Schema validation checks structure, not factual correctness. A valid JSON response can still contain false claims.

## Prompt Injection Risks

Documents and user inputs may contain malicious instructions.

The prompt should explicitly treat retrieved passages as untrusted reference material. However, prompt instructions alone are not a complete security boundary.

Application-level controls are still necessary.

## Testing

Test prompts with:
- Relevant evidence.
- Missing evidence.
- Contradictory evidence.
- Irrelevant passages.
- Malicious instructions inside documents.
- Questions requiring multiple passages.

## Key Takeaway

A good RAG prompt defines evidence-handling behavior clearly, but reliable systems also require retrieval validation and application-level security.
