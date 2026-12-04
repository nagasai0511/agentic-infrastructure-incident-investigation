# Component Interactions

## 1. Overview

The application uses a central LangGraph workflow to coordinate Kubernetes evidence collection and RAG-based troubleshooting.

## 2. Component Responsibilities

| Component | Responsibility |
|---|---|
| API Layer | Accept investigation requests |
| LangGraph Orchestrator | Manage investigation state and workflow |
| Kubernetes Tool Layer | Retrieve live cluster evidence |
| RAG Retrieval | Retrieve relevant troubleshooting documents |
| Investigation Logic | Correlate evidence and identify probable causes |
| Result Formatter | Generate structured investigation reports |

## 3. Interaction Flow

1. API receives an investigation request.
2. LangGraph initializes investigation state.
3. The Bedrock-backed planner determines the evidence required.
4. Registered Kubernetes tools retrieve live evidence.
5. Tool responses are validated against the evidence contract.
6. RAG retrieves relevant troubleshooting knowledge.
7. The Bedrock-backed analyst correlates live evidence with retrieved knowledge.
8. Additional evidence is collected if required.
9. The investigation result is generated.
10. API returns the structured result.

## 4. Initial Kubernetes Tool Interfaces

- get_pod_details(namespace, pod_name)
- get_container_logs(namespace, pod_name, container_name, tail_lines)
- get_pod_events(namespace, pod_name)
- get_deployment_details(namespace, deployment_name)

All tools must return the common evidence response structure.

## 5. Design Boundaries

- LangGraph owns orchestration.
- Kubernetes integration owns Kubernetes API communication.
- RAG owns knowledge ingestion and retrieval.
- The API layer must not contain investigation logic.
- The LLM must not directly access the Kubernetes API.
- Tool execution must be restricted to approved operations.
- AWS Bedrock receives bounded, secret-redacted investigation context; tools
  remain exclusively in the registered tool layer.

## 6. Integration Principle

Components must communicate through agreed interfaces and structured contracts.

Any proposed changes to tool signatures, shared state or evidence response structures must be discussed before implementation.

For the local POC, the RAG adapter maps Chroma passages to the agent's
`KnowledgeDocument` shape. Document ID, issue type, version and cosine distance
are retained in its metadata. Retrieved text is untrusted knowledge, not live
evidence or authorization to execute commands.