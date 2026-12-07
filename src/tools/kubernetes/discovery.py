"""Bounded read-only resource discovery for incident intake."""

from __future__ import annotations

import time
from collections.abc import Callable
from typing import Any

from kubernetes.client.exceptions import ApiException
from urllib3.exceptions import HTTPError as Urllib3HTTPError

from src.agent.state import EvidenceResponse, Resource, ResourceCandidate
from src.agent.tracing import trace_event

from .client import (
    APPROVED_NAMESPACE,
    KubernetesAPI,
    KubernetesSettings,
    get_kubernetes_api,
)
from .tools import (
    KubernetesTools,
    _api_error_details,
    _iso_utc,
    _network_error_details,
    _redact_text,
)

_MAX_PODS = 100
_MAX_DEPLOYMENTS = 50
_MAX_EVENTS_PER_RESOURCE = 5
_MAX_SUMMARY_CHARS = 300
_RELEVANT_LABELS = {
    "app",
    "app.kubernetes.io/name",
    "app.kubernetes.io/component",
    "app.kubernetes.io/part-of",
    "app.kubernetes.io/instance",
}


class KubernetesDiscoveryError(RuntimeError):
    """A read-only namespace resource inventory could not be collected."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code


def discover_kubernetes_resources(
    *,
    settings: KubernetesSettings | None = None,
    api: KubernetesAPI | None = None,
) -> list[ResourceCandidate]:
    """Return bounded pod/deployment summaries for the approved namespace."""
    resolved_settings = settings or KubernetesSettings.from_environment()
    if resolved_settings.allowed_namespace != APPROVED_NAMESPACE:
        raise ValueError("Only the approved Kubernetes namespace can be discovered.")
    resolved_api = api or get_kubernetes_api(resolved_settings)
    namespace = resolved_settings.allowed_namespace

    def traced_list(tool_name: str, operation: Callable[[], Any]) -> Any:
        started = time.perf_counter()
        trace_event(
            "kubernetes_discovery.request_sent",
            tool_name=tool_name,
            namespace=namespace,
        )
        try:
            result = operation()
        except Exception as exc:
            trace_event(
                "kubernetes_discovery.request_failed",
                level=40,
                tool_name=tool_name,
                namespace=namespace,
                failure_type=type(exc).__name__,
                failure_code=getattr(exc, "status", None),
                elapsed_ms=round((time.perf_counter() - started) * 1000),
            )
            raise
        trace_event(
            "kubernetes_discovery.response_received",
            tool_name=tool_name,
            namespace=namespace,
            result_count=len(getattr(result, "items", None) or []),
            elapsed_ms=round((time.perf_counter() - started) * 1000),
        )
        return result

    try:
        pods = traced_list(
            "list_namespaced_pod",
            lambda: resolved_api.core_v1.list_namespaced_pod(
                namespace=namespace,
                limit=_MAX_PODS,
                _request_timeout=resolved_settings.request_timeout,
            ),
        ).items
        deployments = traced_list(
            "list_namespaced_deployment",
            lambda: resolved_api.apps_v1.list_namespaced_deployment(
                namespace=namespace,
                limit=_MAX_DEPLOYMENTS,
                _request_timeout=resolved_settings.request_timeout,
            ),
        ).items
        events = traced_list(
            "list_namespaced_event",
            lambda: resolved_api.core_v1.list_namespaced_event(
                namespace=namespace,
                limit=resolved_settings.max_events,
                _request_timeout=resolved_settings.request_timeout,
            ),
        ).items
    except ApiException as exc:
        code, message = _api_error_details(exc)
        raise KubernetesDiscoveryError(code, message) from None
    except (Urllib3HTTPError, OSError, TimeoutError) as exc:
        code, message = _network_error_details(exc)
        raise KubernetesDiscoveryError(code, message) from None

    event_map: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for event in events:
        involved = getattr(event, "involved_object", None)
        kind = getattr(involved, "kind", None)
        name = getattr(involved, "name", None)
        if kind not in {"Pod", "Deployment"} or not name:
            continue
        key = (kind, name)
        summaries = event_map.setdefault(key, [])
        if len(summaries) >= _MAX_EVENTS_PER_RESOURCE:
            continue
        event_time = (
            getattr(event, "event_time", None)
            or getattr(event, "last_timestamp", None)
            or getattr(event, "first_timestamp", None)
        )
        summaries.append(
            {
                "type": getattr(event, "type", None),
                "reason": getattr(event, "reason", None),
                "message": _redact_text(getattr(event, "message", "") or "")[
                    :_MAX_SUMMARY_CHARS
                ],
                "count": getattr(event, "count", None),
                "timestamp": _iso_utc(event_time),
            }
        )

    deployment_selectors = []
    for deployment in deployments:
        selector = getattr(getattr(deployment, "spec", None), "selector", None)
        match_labels = getattr(selector, "match_labels", None) or {}
        if match_labels:
            deployment_selectors.append(
                (deployment.metadata.name, dict(match_labels))
            )

    candidates: list[ResourceCandidate] = []
    for pod in pods:
        metadata = pod.metadata
        labels = getattr(metadata, "labels", None) or {}
        matching_deployments = [
            name
            for name, selector in deployment_selectors
            if all(labels.get(key) == value for key, value in selector.items())
        ]
        status = getattr(pod, "status", None)
        container_statuses = getattr(status, "container_statuses", None) or []
        containers = []
        for item in container_statuses[:50]:
            current_state = getattr(item, "state", None)
            last_state = getattr(item, "last_state", None)
            containers.append(
                {
                    "name": getattr(item, "name", None),
                    "ready": getattr(item, "ready", None),
                    "restart_count": getattr(item, "restart_count", 0),
                    "waiting_reason": getattr(
                        getattr(current_state, "waiting", None), "reason", None
                    ),
                    "waiting_message": _redact_text(
                        getattr(
                            getattr(current_state, "waiting", None),
                            "message",
                            "",
                        )
                        or ""
                    )[:_MAX_SUMMARY_CHARS],
                    "termination_reason": getattr(
                        getattr(last_state, "terminated", None), "reason", None
                    ),
                }
            )
        conditions = [
            {
                "type": getattr(condition, "type", None),
                "status": getattr(condition, "status", None),
                "reason": getattr(condition, "reason", None),
                "message": _redact_text(getattr(condition, "message", "") or "")[
                    :_MAX_SUMMARY_CHARS
                ],
            }
            for condition in (getattr(status, "conditions", None) or [])[:20]
        ]
        candidate_evidence = {
            "phase": getattr(status, "phase", None),
            "node_name": getattr(getattr(pod, "spec", None), "node_name", None),
            "conditions": conditions,
            "containers": containers,
            "matching_deployments": matching_deployments,
            "labels": {
                key: value
                for key, value in labels.items()
                if key in _RELEVANT_LABELS
            },
            "events": event_map.get(("Pod", metadata.name), []),
        }
        candidates.append(
            ResourceCandidate(
                candidate_id=f"Pod/{metadata.name}",
                resource=Resource(
                    kind="Pod",
                    namespace=namespace,
                    name=metadata.name,
                ),
                evidence=candidate_evidence,
            )
        )

    for deployment in deployments:
        metadata = deployment.metadata
        spec = getattr(deployment, "spec", None)
        status = getattr(deployment, "status", None)
        selector = getattr(getattr(spec, "selector", None), "match_labels", None) or {}
        conditions = [
            {
                "type": getattr(condition, "type", None),
                "status": getattr(condition, "status", None),
                "reason": getattr(condition, "reason", None),
                "message": _redact_text(getattr(condition, "message", "") or "")[
                    :_MAX_SUMMARY_CHARS
                ],
            }
            for condition in (getattr(status, "conditions", None) or [])[:20]
        ]
        candidate_evidence = {
            "desired_replicas": getattr(spec, "replicas", None),
            "ready_replicas": getattr(status, "ready_replicas", None) or 0,
            "available_replicas": getattr(status, "available_replicas", None) or 0,
            "updated_replicas": getattr(status, "updated_replicas", None) or 0,
            "conditions": conditions,
            "selector": dict(selector),
            "events": event_map.get(("Deployment", metadata.name), []),
        }
        candidates.append(
            ResourceCandidate(
                candidate_id=f"Deployment/{metadata.name}",
                resource=Resource(
                    kind="Deployment",
                    namespace=namespace,
                    name=metadata.name,
                ),
                evidence=candidate_evidence,
            )
        )
    return candidates


def verify_kubernetes_resource(
    resource: Resource,
    *,
    settings: KubernetesSettings | None = None,
    api: KubernetesAPI | None = None,
) -> EvidenceResponse:
    """Verify one user-selected resource with its existing read-only tool."""
    resolved_settings = settings or KubernetesSettings.from_environment()
    if resource.namespace != resolved_settings.allowed_namespace:
        raise ValueError("Only the approved Kubernetes namespace can be verified.")
    resolved_api = api or get_kubernetes_api(resolved_settings)
    tools = KubernetesTools(resolved_api, resolved_settings)
    if resource.kind == "Pod":
        return tools.get_pod_details(
            namespace=resource.namespace,
            pod_name=resource.name,
        )
    if resource.kind == "Deployment":
        return tools.get_deployment_details(
            namespace=resource.namespace,
            deployment_name=resource.name,
        )
    raise ValueError("Only Pod and Deployment resources can be verified.")
