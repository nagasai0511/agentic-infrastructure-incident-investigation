# Architecture Decision Records

## ADR-001: Kubernetes Platform

**Decision:** Use K3s hosted on Ubuntu VM for the initial POC.

**Status:** Accepted

**Reason:** Lightweight Kubernetes environment suitable for incident simulation and development.

## ADR-002: Agent Deployment

**Decision:** Host the Agentic AI application on a separate Ubuntu VM.

**Status:** Accepted

**Reason:** Separates the application from the Kubernetes cluster and allows private API connectivity.

## ADR-003: Agent Orchestration

**Decision:** Use one central LangGraph workflow.

**Status:** Accepted

**Reason:** Provides controlled orchestration, shared state and iterative evidence collection without introducing unnecessary multiple agents.

## ADR-004: Kubernetes Integration

**Decision:** Use the official Kubernetes Python client.

**Status:** Accepted

**Reason:** Provides programmatic access to Kubernetes resources and supports structured evidence collection.

## ADR-005: Kubernetes Security

**Decision:** Use a dedicated read-only ServiceAccount with restricted namespace-level RBAC.

**Status:** Accepted

**Reason:** Limits access to the minimum permissions required for investigation.

## ADR-006: Knowledge Retrieval

**Decision:** Implement RAG for troubleshooting knowledge.

**Status:** Accepted

**Reason:** Allows the agent to combine live infrastructure evidence with relevant operational guidance.

## ADR-007: Vector Database

**Decision:** Use local persistent ChromaDB for the initial POC, with local
`BAAI/bge-small-en-v1.5` embeddings.

**Status:** Accepted for the local POC

**Reason:** Supports development and testing without an external vector database
or sending embedding inputs to a hosted embedding service.

**Open items:** Cosmos DB remains deferred; confirm its API, deployment model
and embedding compatibility before any future migration.

## ADR-008: Remediation

**Decision:** Keep the initial POC read-only.

**Status:** Accepted

**Reason:** Recommendations will be reviewed and executed manually by engineers. Autonomous remediation is outside the initial scope.


## ADR-009: LLM Provider

**Decision:** Use AWS Bedrock as the exclusive LLM provider for the agent.

**Status:** Accepted

**Reason:** Provides a managed model endpoint through the Bedrock Converse API.
The application supports Bedrock API keys and the standard AWS credential
provider chain. It does not fall back to another provider.

**Security:** Request content is sent to AWS Bedrock. Inputs are bounded and
secret-like values are redacted; review the applicable data-handling and model
retention settings before sending incident data.

## ADR-010: General Infrastructure Operations

**Decision:** Route operational status requests and incident investigations
through one central LangGraph workflow using structured intent classification.

**Status:** Accepted for the POC

**Reason:** Engineers can request live status with one natural-language input
without forcing informational questions through incident analysis or RAG.
Operational summaries are computed from read-only API evidence; incident
investigation retains the existing Bedrock/RAG workflow.

**Security:** Namespaced reads remain limited to `online-boutique`. Optional
node visibility uses a separate ClusterRole limited to `get`, `list`, and
`watch` on nodes. It does not grant node mutations, Secret access, or resource
access in other namespaces. Capacity/allocatable data is not utilization.