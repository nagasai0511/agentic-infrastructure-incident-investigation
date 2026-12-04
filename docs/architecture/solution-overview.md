# Agentic AI for Infrastructure Incident Investigation

## 1. Objective

Build an Agentic AI application that assists infrastructure engineers in investigating incidents by collecting infrastructure evidence, correlating findings, identifying probable root causes and recommending corrective actions.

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

## 4. Investigation Workflow

1. Receive an incident description or Kubernetes resource reference.
2. Understand the incident and identify the affected resource.
3. Plan the evidence required.
4. Select and invoke approved Kubernetes tools.
5. Collect and validate tool responses.
6. Retrieve relevant troubleshooting knowledge.
7. Correlate evidence and evaluate possible root causes.
8. Identify missing information or conflicting findings.
9. Produce a structured investigation report.
10. Present recommendations for engineer review.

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