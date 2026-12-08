# Kubernetes Evidence Contract

## 1. Purpose

Define a common response structure for all infrastructure investigation tools.

The contract enables the Kubernetes integration layer and LangGraph orchestrator to exchange evidence consistently.

## 2. Standard Response Structure

```json
{
  "tool_name": "get_pod_details",
  "status": "success",
  "resource": {
    "kind": "Pod",
    "namespace": "online-boutique",
    "name": "frontend-example"
  },
  "evidence": {},
  "source": "kubernetes_api",
  "collected_at": "2026-12-03T10:30:00Z",
  "error": null
}
```

## 3. Response Fields

| Field | Description |
|---|---|
| tool_name | Name of the executed tool |
| status | success, error or insufficient |
| resource | Kubernetes resource identification |
| evidence | Structured evidence collected |
| source | Evidence source |
| collected_at | UTC timestamp |
| error | Error details, if applicable |

## 4. Error Response Example

```json
{
  "tool_name": "get_pod_details",
  "status": "error",
  "resource": {
    "kind": "Pod",
    "namespace": "online-boutique",
    "name": "frontend-example"
  },
  "evidence": {},
  "source": "kubernetes_api",
  "collected_at": "2026-12-03T10:30:00Z",
  "error": {
    "code": "RESOURCE_NOT_FOUND",
    "message": "The requested pod was not found."
  }
}
```

## 5. Initial Tool Contracts

### get_pod_details

Inputs:
- namespace
- pod_name

Evidence may include:
- Pod phase
- Pod conditions
- Container states
- Restart counts
- Container waiting reasons
- Container termination reasons
- Startup, liveness, and readiness probe action types and bounded settings
- Image references
- Node assignment

Probe evidence omits exec command contents, HTTP headers, and action hosts.
For HTTP probes, include only a bounded path, port, and scheme.

### get_container_logs

Inputs:
- namespace
- pod_name
- container_name
- tail_lines

Evidence may include:
- Log output
- Container name
- Whether previous logs were requested
- Truncation information

Apply a configurable maximum log-line limit.

### get_pod_events

Inputs:
- namespace
- pod_name

Evidence may include:
- Event reason
- Event message
- Event type
- Event timestamp
- Event count

### get_deployment_details

Inputs:
- namespace
- deployment_name

Evidence may include:
- Desired replicas
- Available replicas
- Ready replicas
- Deployment conditions
- Pod selector
- Associated ReplicaSet information

## 6. Validation Rules

- Namespace must be explicitly validated against the approved namespace.
- Resource names must be validated.
- Tool inputs must have sensible length limits.
- Log output must be bounded.
- API errors must be represented using the standard error structure.
- No secrets or credentials may be included in evidence.
- Tool responses must not contain unrestricted raw cluster dumps.

## 7. Status Definitions

- success: Evidence was retrieved successfully.
- error: The tool could not complete the operation.
- insufficient: The operation completed, but the available evidence is insufficient for the requested investigation.

## 8. Integration Rules

All Kubernetes tools must follow this contract.

The LangGraph workflow must consume the standard structure rather than depending on Kubernetes client-specific response objects.
