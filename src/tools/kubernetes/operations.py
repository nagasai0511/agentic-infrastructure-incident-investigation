"""Bounded read-only Kubernetes inventory tools for operational visibility."""

from __future__ import annotations

import time
from datetime import datetime, timezone
from typing import Any, Callable

from kubernetes.client.exceptions import ApiException
from urllib3.exceptions import HTTPError as Urllib3HTTPError

from src.agent.state import EvidenceError, EvidenceResponse, Resource
from src.agent.tracing import fingerprint, trace_event

from .client import APPROVED_NAMESPACE, KubernetesAPI, KubernetesSettings
from .tools import _api_error_details, _iso_utc, _network_error_details, _redact_text

_MAX_LIST_ITEMS = 500
_MAX_CONTAINERS_PER_POD = 50
_MAX_EVENTS = 100
_POD_PHASES = {"Pending", "Running", "Succeeded", "Failed", "Unknown"}
_PRESSURE_CONDITIONS = {
    "MemoryPressure",
    "DiskPressure",
    "PIDPressure",
    "NetworkUnavailable",
}


class KubernetesOperationalTools:
    """Provide status-only summaries without exposing raw Kubernetes objects."""

    def __init__(self, api: KubernetesAPI, settings: KubernetesSettings) -> None:
        self._api = api
        self._settings = settings

    def _resource(self, kind: str, name: str = "all") -> Resource:
        namespace = self._settings.allowed_namespace if kind != "NodeList" else "cluster"
        return Resource(kind=kind, namespace=namespace, name=name)

    def _response(
        self,
        tool_name: str,
        resource: Resource,
        *,
        evidence: dict[str, Any] | None = None,
        error: EvidenceError | None = None,
    ) -> EvidenceResponse:
        return EvidenceResponse(
            tool_name=tool_name,
            status="error" if error else "success",
            resource=resource,
            evidence=evidence or {},
            source="kubernetes_api",
            collected_at=datetime.now(timezone.utc),
            error=error,
        )

    def _collect(
        self,
        tool_name: str,
        resource: Resource,
        operation: Callable[[], dict[str, Any]],
    ) -> EvidenceResponse:
        started = time.perf_counter()
        trace_event(
            "kubernetes_tool.request_sent",
            tool_name=tool_name,
            resource_kind=resource.kind,
            resource_name=resource.name,
            namespace=resource.namespace,
        )
        try:
            result = self._response(tool_name, resource, evidence=operation())
        except ApiException as exc:
            code, message = _api_error_details(exc)
        except (Urllib3HTTPError, OSError, TimeoutError) as exc:
            code, message = _network_error_details(exc)
        except Exception as exc:
            trace_event(
                "kubernetes_tool.request_failed",
                level=40,
                tool_name=tool_name,
                resource_kind=resource.kind,
                resource_name=resource.name,
                namespace=resource.namespace,
                failure_type=type(exc).__name__,
                elapsed_ms=round((time.perf_counter() - started) * 1000),
            )
            raise
        else:
            trace_event(
                "kubernetes_tool.response_received",
                tool_name=tool_name,
                resource_kind=resource.kind,
                resource_name=resource.name,
                namespace=resource.namespace,
                status=result.status,
                evidence_keys=sorted(str(key) for key in result.evidence.keys())[:50],
                evidence_sha256=fingerprint(result.model_dump_json()),
                elapsed_ms=round((time.perf_counter() - started) * 1000),
            )
            return result
        result = self._response(
            tool_name,
            resource,
            error=EvidenceError(code=code, message=message),
        )
        trace_event(
            "kubernetes_tool.response_received",
            level=40,
            tool_name=tool_name,
            resource_kind=resource.kind,
            resource_name=resource.name,
            namespace=resource.namespace,
            status=result.status,
            error_code=code,
            evidence_sha256=fingerprint(result.model_dump_json()),
            elapsed_ms=round((time.perf_counter() - started) * 1000),
        )
        return result

    @staticmethod
    def _ready(status: Any) -> bool:
        return any(
            getattr(condition, "type", None) == "Ready"
            and getattr(condition, "status", None) == "True"
            for condition in (getattr(status, "conditions", None) or [])
        )

    @staticmethod
    def _conditions(conditions: Any) -> list[dict[str, Any]]:
        return [
            {
                "type": getattr(condition, "type", None),
                "status": getattr(condition, "status", None),
                "reason": getattr(condition, "reason", None),
                "message": _redact_text(
                    getattr(condition, "message", "") or ""
                )[:500],
                "last_transition_time": _iso_utc(
                    getattr(condition, "last_transition_time", None)
                ),
            }
            for condition in (conditions or [])[:50]
        ]

    def list_pods(
        self,
        *,
        namespace: str = APPROVED_NAMESPACE,
        node_name: str | None = None,
        phase: str | None = None,
        not_running: bool | None = None,
        minimum_restarts: int | None = None,
    ) -> EvidenceResponse:
        if namespace != self._settings.allowed_namespace:
            raise ValueError("Only the approved Kubernetes namespace is allowed.")
        if node_name is not None:
            from .tools import _validate_name

            _validate_name(node_name, field="node name")
        if phase is not None and phase not in _POD_PHASES:
            raise ValueError("Invalid Kubernetes pod phase.")
        if not_running is not None and type(not_running) is not bool:
            raise ValueError("not_running must be a boolean.")
        if minimum_restarts is not None and (
            type(minimum_restarts) is not int or not 0 <= minimum_restarts <= 10_000
        ):
            raise ValueError("minimum_restarts must be between 0 and 10000.")

        resource = self._resource("PodList")

        def collect() -> dict[str, Any]:
            response = self._api.core_v1.list_namespaced_pod(
                namespace=namespace,
                limit=_MAX_LIST_ITEMS,
                _request_timeout=self._settings.request_timeout,
            )
            items = list(getattr(response, "items", None) or [])
            pods = []
            for pod in items:
                metadata = getattr(pod, "metadata", None)
                status = getattr(pod, "status", None)
                spec = getattr(pod, "spec", None)
                container_statuses = (
                    getattr(status, "container_statuses", None) or []
                )[:_MAX_CONTAINERS_PER_POD]
                containers = []
                for container in container_statuses:
                    state = getattr(container, "state", None)
                    last_state = getattr(container, "last_state", None)
                    waiting = getattr(state, "waiting", None)
                    terminated = getattr(state, "terminated", None)
                    previous_terminated = getattr(last_state, "terminated", None)
                    containers.append(
                        {
                            "name": getattr(container, "name", None),
                            "ready": getattr(container, "ready", False),
                            "restart_count": getattr(container, "restart_count", 0),
                            "waiting_reason": getattr(waiting, "reason", None),
                            "waiting_message": _redact_text(
                                getattr(waiting, "message", "") or ""
                            )[:500],
                            "termination_reason": (
                                getattr(terminated, "reason", None)
                                or getattr(previous_terminated, "reason", None)
                            ),
                        }
                    )
                pod_summary = {
                    "name": getattr(metadata, "name", None),
                    "namespace": getattr(metadata, "namespace", namespace),
                    "node": getattr(spec, "node_name", None) or "Unassigned",
                    "phase": getattr(status, "phase", None) or "Unknown",
                    "ready": self._ready(status),
                    "ready_containers": sum(
                        bool(container["ready"]) for container in containers
                    ),
                    "container_count": len(containers),
                    "restart_count": sum(
                        int(container["restart_count"] or 0)
                        for container in containers
                    ),
                    "containers": containers,
                    "conditions": self._conditions(
                        getattr(status, "conditions", None)
                    ),
                }
                if node_name and pod_summary["node"] != node_name:
                    continue
                if phase and pod_summary["phase"] != phase:
                    continue
                if not_running and pod_summary["phase"] == "Running":
                    continue
                if (
                    minimum_restarts is not None
                    and pod_summary["restart_count"] < minimum_restarts
                ):
                    continue
                pods.append(pod_summary)
            metadata = getattr(response, "metadata", None)
            return {
                "items": pods,
                "returned": len(pods),
                "truncated": bool(getattr(metadata, "_continue", None)),
                "filters": {
                    "node_name": node_name,
                    "phase": phase,
                    "not_running": not_running,
                    "minimum_restarts": minimum_restarts,
                },
            }

        return self._collect("list_pods", resource, collect)

    def list_deployments(
        self, *, namespace: str = APPROVED_NAMESPACE
    ) -> EvidenceResponse:
        if namespace != self._settings.allowed_namespace:
            raise ValueError("Only the approved Kubernetes namespace is allowed.")
        resource = self._resource("DeploymentList")

        def collect() -> dict[str, Any]:
            response = self._api.apps_v1.list_namespaced_deployment(
                namespace=namespace,
                limit=_MAX_LIST_ITEMS,
                _request_timeout=self._settings.request_timeout,
            )
            items = list(getattr(response, "items", None) or [])
            deployments = []
            for item in items:
                metadata = getattr(item, "metadata", None)
                spec = getattr(item, "spec", None)
                status = getattr(item, "status", None)
                desired = getattr(spec, "replicas", None) or 0
                available = getattr(status, "available_replicas", None) or 0
                deployments.append(
                    {
                        "name": getattr(metadata, "name", None),
                        "namespace": getattr(metadata, "namespace", namespace),
                        "desired": desired,
                        "ready": getattr(status, "ready_replicas", None) or 0,
                        "available": available,
                        "unavailable": max(desired - available, 0),
                        "updated": getattr(status, "updated_replicas", None) or 0,
                        "conditions": self._conditions(
                            getattr(status, "conditions", None)
                        ),
                        "selector": dict(
                            getattr(
                                getattr(spec, "selector", None),
                                "match_labels",
                                None,
                            )
                            or {}
                        ),
                    }
                )
            metadata = getattr(response, "metadata", None)
            return {
                "items": deployments,
                "returned": len(deployments),
                "truncated": bool(getattr(metadata, "_continue", None)),
            }

        return self._collect("list_deployments", resource, collect)

    def list_nodes(self) -> EvidenceResponse:
        resource = self._resource("NodeList")

        def collect() -> dict[str, Any]:
            response = self._api.core_v1.list_node(
                limit=_MAX_LIST_ITEMS,
                _request_timeout=self._settings.request_timeout,
            )
            nodes = []
            for node in list(getattr(response, "items", None) or []):
                metadata = getattr(node, "metadata", None)
                status = getattr(node, "status", None)
                spec = getattr(node, "spec", None)
                conditions = self._conditions(getattr(status, "conditions", None))
                by_type = {item["type"]: item for item in conditions}
                ready = by_type.get("Ready", {}).get("status") == "True"
                nodes.append(
                    {
                        "name": getattr(metadata, "name", None),
                        "ready": ready,
                        "conditions": conditions,
                        "pressures": {
                            name: (
                                by_type[name]["status"]
                                if name in by_type
                                else "NotReported"
                            )
                            for name in sorted(_PRESSURE_CONDITIONS)
                        },
                        "roles": sorted(
                            key.removeprefix("node-role.kubernetes.io/")
                            for key in (getattr(metadata, "labels", None) or {})
                            if key.startswith("node-role.kubernetes.io/")
                        ),
                        "kubernetes_version": getattr(
                            getattr(status, "node_info", None),
                            "kubelet_version",
                            None,
                        ),
                        "capacity": dict(getattr(status, "capacity", None) or {}),
                        "allocatable": dict(
                            getattr(status, "allocatable", None) or {}
                        ),
                        "unschedulable": bool(
                            getattr(spec, "unschedulable", False)
                        ),
                    }
                )
            metadata = getattr(response, "metadata", None)
            return {
                "items": nodes,
                "returned": len(nodes),
                "truncated": bool(getattr(metadata, "_continue", None)),
                "utilization_available": False,
            }

        return self._collect("list_nodes", resource, collect)

    def list_warning_events(
        self, *, namespace: str = APPROVED_NAMESPACE
    ) -> EvidenceResponse:
        if namespace != self._settings.allowed_namespace:
            raise ValueError("Only the approved Kubernetes namespace is allowed.")
        resource = self._resource("WarningEventList")

        def collect() -> dict[str, Any]:
            response = self._api.core_v1.list_namespaced_event(
                namespace=namespace,
                field_selector="type=Warning",
                limit=min(_MAX_EVENTS, self._settings.max_events),
                _request_timeout=self._settings.request_timeout,
            )
            items = []
            for event in list(getattr(response, "items", None) or []):
                involved = getattr(event, "involved_object", None)
                items.append(
                    {
                        "type": getattr(event, "type", None),
                        "reason": getattr(event, "reason", None),
                        "message": _redact_text(
                            getattr(event, "message", "") or ""
                        )[:500],
                        "count": getattr(event, "count", None),
                        "resource_kind": getattr(involved, "kind", None),
                        "resource_name": getattr(involved, "name", None),
                        "timestamp": _iso_utc(
                            getattr(event, "event_time", None)
                            or getattr(event, "last_timestamp", None)
                            or getattr(event, "first_timestamp", None)
                        ),
                    }
                )
            metadata = getattr(response, "metadata", None)
            return {
                "items": items,
                "returned": len(items),
                "truncated": bool(getattr(metadata, "_continue", None)),
            }

        return self._collect("list_warning_events", resource, collect)
