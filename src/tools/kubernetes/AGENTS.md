# Kubernetes Tools — Module Instructions

Read the root `AGENTS.md` and `docs/design/evidence-contract.md` before implementation.

## Responsibility

Implement the Kubernetes integration layer using the official Kubernetes Python client.

## Initial Scope

- Kubernetes client configuration and connectivity validation.
- `get_pod_details`
- `get_container_logs`
- `get_pod_events`
- `get_deployment_details`

## Requirements

- Use the dedicated read-only ServiceAccount.
- Restrict access to the approved `online-boutique` namespace for the initial POC.
- Follow the common evidence contract.
- Validate all tool inputs.
- Apply limits to log output.
- Handle API errors, timeouts and missing resources.
- Do not access Secrets, execute commands inside pods or modify resources.
- Do not implement LangGraph orchestration or RAG logic.

## Testing

Include unit tests with mocked Kubernetes API responses and integration tests against the K3s cluster.

Do not run destructive tests against the shared cluster.