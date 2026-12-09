# Component Interactions

## 1. Overview

The application uses a central LangGraph workflow to route operational status
requests and coordinate incident investigation.

## 2. Component Responsibilities

| Component | Responsibility |
|---|---|
| Streamlit UI | Accept an incident description or Jira issue key and render results |
| Jira Cloud Integration | Read a SUP issue and bounded plain-text attachments using fixed GET-only requests |
| Intent Classifier | Return a validated Bedrock intent and bounded filters |
| LangGraph Orchestrator | Route operational visibility or incident investigation |
| Kubernetes Tool Layer | Retrieve namespace-scoped evidence and optional read-only node inventory |
| RAG Retrieval | Retrieve troubleshooting guidance for incidents only |
| Investigation Logic | Correlate evidence and identify probable causes |
| Result Formatter | Generate structured investigation reports |

## 3. Interaction Flow

1. Streamlit accepts either a direct description or a Jira `SUP` issue key.
   Jira intake uses the configured Atlassian Cloud site and fetches the issue
   summary, description, and approved text attachments through fixed GET-only
   requests. Jira content remains untrusted incident context and is not added
   to Kubernetes evidence or RAG knowledge.
2. Streamlit passes the direct or Jira-enriched description to the central
   LangGraph.
3. The Bedrock intent classifier validates the requested workflow and scope.
4. Operational intents collect bounded list evidence and generate a
   deterministic status summary without invoking RAG or incident analysis.
5. Incident intent verifies an unambiguous explicitly named pod or deployment.
   If no target is named or its name hint is not found, discovery matches the
   reported symptoms against live resource summaries, scoped to the inferred
   resource kind and ranked by evidence plus name/label similarity. A confident,
   evidence-supported selection proceeds without user input. For ambiguous
   matches, show only the top five ranked candidates; evaluate ambiguity across
   the full match set before limiting the choices. Identifying a target does
   not confirm the reported root cause.
6. After resource verification, the existing Bedrock-backed planner selects
   registered read tools.
7. Tool responses are validated against the evidence contract.
8. RAG retrieves relevant troubleshooting knowledge for the incident branch.
9. The Bedrock analyst correlates live evidence with retrieved knowledge.
10. The investigation result is generated and requires engineer review.
11. Unknown intent returns a clarification question without accessing cluster
    resources.

For completed incident investigations, the assistant graph also requests a
bounded Bedrock summary of confirmed facts and retrieved knowledge. Summaries
retain citations and do not treat knowledge as live evidence. If summary
generation fails, the investigation report remains available with a warning
and its underlying evidence and knowledge.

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
- Operational tool methods are fixed application callbacks, not LLM-selected
  actions. Node reads require the separate minimal read-only ClusterRole.
- Namespaced status and event reads remain restricted to `online-boutique`.
- Node capacity/allocatable data is not actual resource utilization.
- Jira access is configured for a dedicated account with view-only project
  permissions. The integration exposes no write operations and accepts only
  `SUP-<number>` issue keys. Attachment downloads are limited to five approved
  text files, at most 1 MiB per file and 5 MiB total.

## 6. Integration Principle

Components must communicate through agreed interfaces and structured contracts.

Any proposed changes to tool signatures, shared state or evidence response structures must be discussed before implementation.

For the local POC, the RAG adapter maps Chroma passages to the agent's
`KnowledgeDocument` shape. Document ID, issue type, version and cosine distance
are retained in its metadata. Retrieved text is untrusted knowledge, not live
evidence or authorization to execute commands.