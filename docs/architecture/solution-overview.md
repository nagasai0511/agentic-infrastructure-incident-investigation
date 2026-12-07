# Agentic AI for Infrastructure Incident Investigation

## 1. Objective

Build an Agentic AI application that assists infrastructure engineers with
operational visibility and incident investigation using live infrastructure
evidence, troubleshooting knowledge and human-reviewed recommendations.

The initial POC focuses on Kubernetes incidents running on K3s hosted on Ubuntu VMs.

## 2. Deployment Environment

| Component | Environment |
|---|---|
| Kubernetes Cluster | K3s on Ubuntu VM |
| Sample Application | Google Online Boutique |
| Agent Application | Separate Ubuntu VM |
| Kubernetes Integration | Python Kubernetes Client |
| Agent Orchestration | LangGraph |
| LLM Provider | AWS Bedrock |
| Knowledge Retrieval | RAG |
| Vector Database | Local ChromaDB for the POC; Cosmos DB deferred |
| API Layer | FastAPI |

The Agent VM connects to the Kubernetes API privately using a dedicated read-only ServiceAccount.

Environment-specific IP addresses and credentials must be supplied through configuration, never hardcoded in application code.

## 3. High-Level Architecture

The solution consists of five logical components:

1. **Agent Orchestrator:** LangGraph workflow responsible for coordinating investigation.
2. **Kubernetes Tools:** Collect live evidence from pods, logs, events and deployments.
3. **Knowledge Retrieval:** Retrieves relevant troubleshooting guidance using RAG.
4. **Investigation Engine:** Correlates live evidence with retrieved knowledge and evaluates probable causes.
5. **API Layer:** Exposes investigation requests and structured results.

## 4. Assistant Workflow

1. Receive one natural-language infrastructure request.
2. Classify intent with a structured Bedrock response.
3. Route status requests to bounded Kubernetes reads and deterministic
   operational summaries.
4. Route incident descriptions to the existing incident classification,
   resource discovery and clarification flow.
5. Plan incident evidence collection and invoke only registered read tools.
6. Collect and validate evidence against the existing contract.
7. Retrieve troubleshooting knowledge for incident requests only.
8. Correlate evidence and identify missing or conflicting information.
9. Produce a structured incident investigation report for engineer review.
10. Ask for clarification when intent or resource selection is ambiguous.

The workflow may revisit evidence collection when additional information is required.

## 5. Initial Incident Scenarios

- CrashLoopBackOff
- ImagePullBackOff
- OOMKilled
- Pending Pod
- Deployment Failure

## 6. Security Principles

- Read-only Kubernetes access.
- Dedicated ServiceAccount with restricted RBAC.
- No arbitrary shell execution.
- No access to Kubernetes Secrets.
- No pod exec or resource modification.
- No autonomous remediation in the initial POC.
- Human review before corrective action.
- Node visibility uses a separate minimal read-only ClusterRole when enabled;
  it does not grant node mutations or access to Secrets.
- Node capacity and allocatable values are not presented as actual utilization.

## 7. Expected Investigation Output

Each investigation should provide:

- Incident summary
- Affected Kubernetes resource
- Evidence collected
- Probable root cause
- Confidence or evidence strength
- Supporting observations
- Missing or contradictory information
- Recommended next steps
- Knowledge sources referenced
- Investigation execution details