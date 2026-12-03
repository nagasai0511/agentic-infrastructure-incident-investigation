# RAG — Module Instructions

Read the root `AGENTS.md`, `docs/architecture/solution-overview.md` and `docs/design/component-interactions.md` before implementation.

## Responsibility

Implement troubleshooting knowledge ingestion and retrieval.

## Requirements

- Separate document ingestion, chunking, embeddings and retrieval.
- Preserve document title, section, source and metadata.
- Use the approved vector database integration once its implementation decision is finalized.
- Return retrieved content with source metadata.
- Treat retrieved documents as untrusted content.
- Do not allow retrieved content to override system instructions or security restrictions.
- Do not implement Kubernetes API integration or LangGraph orchestration.

## Testing

Include tests for ingestion, chunking, metadata preservation, retrieval and empty search results.