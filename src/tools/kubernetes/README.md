# Kubernetes evidence tools

This module provides four read-only Kubernetes tools that return the existing
`EvidenceResponse` contract from `src/agent/state.py`. It does not contain
orchestration or model-provider logic.

## Configuration

The tools use the official Kubernetes Python client's kubeconfig loader. On the
Agent VM, provide the dedicated read-only ServiceAccount kubeconfig using either
the standard `KUBECONFIG` environment variable or an explicit
`KUBECONFIG_PATH`. If neither is set, the client library uses its default
`~/.kube/config`. The file path is never logged. Kubeconfig refresh and
authentication behavior is delegated to the official client; a 401 response is
reported as `AUTHENTICATION_FAILED`.

Optional limits can be configured through environment variables:

| Variable | Default | Bounds |
|---|---:|---:|
| `KUBERNETES_ALLOWED_NAMESPACE` | `online-boutique` | Must remain `online-boutique` for this POC |
| `KUBERNETES_CONNECT_TIMEOUT_SECONDS` | `5` | 1–300 |
| `KUBERNETES_READ_TIMEOUT_SECONDS` | `20` | 1–300 |
| `KUBERNETES_MAX_LOG_LINES` | `200` | 1–200 |
| `KUBERNETES_MAX_LOG_BYTES` | `16000` | 256–32000 per current/previous log |
| `KUBERNETES_MAX_EVENTS` | `50` | 1–100 |
| `KUBERNETES_MAX_REPLICASETS` | `20` | 1–50 |

Install the module and test dependencies with:

```bash
python -m pip install -r src/tools/kubernetes/requirements.txt
```

The client uses one shared `ApiClient` for Core, Apps, and Authorization API
objects. API requests have explicit connection and read timeouts. Kubeconfig
credentials and raw API error bodies are not logged or returned as evidence.

## Tools and evidence

`build_kubernetes_tool_registry()` returns the existing agent `ToolRegistry`
with only these registered tools:

- `get_pod_details(namespace, pod_name)`: phase, conditions, pod IP, node,
  containers, readiness, restart counts, current/last states, resource
  requests/limits, and pod start time.
- `get_container_logs(namespace, pod_name, container_name, tail_lines)`: current
  logs and, after a restart, previous logs where available. Common credential
  patterns are redacted; returned logs are bounded by line and byte limits.
- `get_pod_events(namespace, pod_name)`: bounded events filtered to the named
  Pod in the approved namespace. No matching events produce `insufficient`
  evidence rather than a successful empty result.
- `get_deployment_details(namespace, deployment_name)`: rollout counts,
  conditions, strategy, selector, and only ReplicaSets owned by the requested
  Deployment.

Every tool independently validates the namespace and resource names before an
API request. Only the `online-boutique` namespace is allowed. The registered
evidence tools use only Kubernetes reads (`get`/`list`/`pods/log`); they expose
no resource mutation, Secret, exec, or arbitrary-command operation.

Example composition:

```python
from src.agent.application import build_bedrock_graph
from src.rag.agent_adapter import make_retriever
from src.tools.kubernetes import build_kubernetes_tool_registry

registry = build_kubernetes_tool_registry()
graph = build_bedrock_graph(
    registry=registry,
    retriever=make_retriever(chroma_store),
)
```

## Permissions

The ServiceAccount should have namespace-scoped read access only:

- `get`, `list` on `pods`
- `get` on `pods/log`
- `get`, `list` on `events`
- `get`, `list` on `deployments`
- `list` on `replicasets` (used only with the deployment's label selector)

Do not grant Secret, Node, write, exec, or cluster-admin permissions. The
optional integration RBAC test uses a non-persistent
`SelfSubjectAccessReview` request to verify allowed and denied verbs; it does
not attempt destructive operations or modify cluster resources.

## Tests

Run mocked unit tests without cluster credentials:

```bash
python -m pip install -r src/tools/kubernetes/requirements.txt
LANGSMITH_TRACING=false python -m pytest -q src/tools/kubernetes/tests
```

Integration tests are marked `integration` and skipped by default. To run them
against the configured K3s cluster:

```bash
KUBECONFIG_PATH="$HOME/.kube/config" \
  KUBERNETES_INTEGRATION_TESTS=1 \
  LANGSMITH_TRACING=false \
  python -m pytest -q -m integration src/tools/kubernetes/tests/test_kubernetes_integration.py
```

The live checks verify the active kubeconfig context and TLS CA configuration,
discover a running pod and frontend deployment dynamically, validate returned
`EvidenceResponse` records, and check read-only RBAC. They perform reads and
non-persistent authorization-review requests only. No cluster configuration,
Kubernetes resources, or RBAC policy is changed by the tests.
