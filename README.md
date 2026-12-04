# Agentic AI for Infrastructure Incident Investigation

An Agentic AI application to assist infrastructure engineers with incident investigation through live infrastructure evidence collection, troubleshooting knowledge retrieval and root cause analysis.

## Initial POC

Kubernetes incident investigation using K3s on Ubuntu and Google Online Boutique.

## Architecture

- Python
- LangGraph
- AWS Bedrock (agent reasoning)
- Kubernetes Python Client
- RAG
- ChromaDB (local POC; Cosmos DB deferred)
- FastAPI

## Project Guidance

Read `AGENTS.md` before contributing.
See `src/agent/README.md` for Bedrock setup and agent usage.

Architecture and interface documentation is maintained under `docs/`.
