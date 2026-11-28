# Deployment and Operations for RAG Systems

## Deployment Architecture

A RAG application may contain:
- API service.
- User interface.
- Embedding model or embedding provider.
- Vector database.
- Lexical search index.
- LLM provider.
- Evaluation and observability services.

These components may run in one environment or be deployed independently.

## Configuration Management

Environment-specific configuration should be externalized.

Common settings include:
- API keys.
- Model identifiers.
- Database connection details.
- Retrieval parameters.
- Logging configuration.
- Timeout values.

Secrets should not be committed to source control.

## Containerization

Docker packages an application and its dependencies into an image.

A containerized RAG service can provide a more consistent environment across development, testing, and deployment.

Docker Compose can coordinate multiple local services.

## CI and Testing

A continuous integration pipeline should run:
- Dependency installation.
- Static lint checks.
- Formatting checks.
- Unit tests.
- Integration tests where appropriate.

A successful local test run does not prove that the remote CI environment works. The pipeline must be executed and inspected.

## Model and Index Versioning

A deployed system should track:
- Embedding model version.
- Corpus version or hash.
- Index version.
- Prompt version.
- Generation model configuration.

This information helps reproduce and investigate behavior.

## Monitoring

Monitor service availability, error rates, resource consumption, request latency, model-provider failures, and retrieval quality.

Operational monitoring should be combined with offline evaluation because a service can be healthy while returning poor answers.

## Rollbacks

Deployments should support returning to a known working application version.

Index and embedding changes may require separate rollback or rebuild procedures.

## Cost Management

Track model calls, token usage, embedding operations, vector storage, compute resources, and network usage.

Caching and batching can reduce cost when implemented without compromising correctness.

## Key Takeaway

Deployment is not complete when the application starts. A reliable RAG system requires reproducible configuration, versioning, monitoring, testing, and recovery procedures.
