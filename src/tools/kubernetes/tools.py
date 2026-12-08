"""Read-only, namespace-scoped Kubernetes evidence tools."""

from __future__ import annotations

import logging
import re
import socket
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Literal

from kubernetes.client.exceptions import ApiException
from urllib3.exceptions import HTTPError as Urllib3HTTPError
from urllib3.exceptions import TimeoutError as Urllib3TimeoutError

from src.agent.state import EvidenceError, EvidenceResponse, Resource

from .client import KubernetesAPI, KubernetesSettings

_LOGGER = logging.getLogger(__name__)
_DNS_SUBDOMAIN = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
_DNS_LABEL = re.compile(r"^[a-z0-9](?:[-a-z0-9]*[a-z0-9])?$")
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|token|secret|api[_ -]?key|authorization|"
    r"access[_ -]?key|client[_ -]?secret|aws_secret_access_key|"
    r"aws_access_key_id|aws_session_token)\b\s*[:=]\s*(['\"]?)[^\s,;\"']+"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_JWT = re.compile(
    r"\beyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,}\b"
)
_AWS_KEY = re.compile(r"\b(?:AKIA|ASIA|ABSK)[A-Z0-9/+=_-]{12,}\b")
_PRIVATE_KEY = re.compile(
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----.*?-----END [A-Z ]*PRIVATE KEY-----",
    re.DOTALL,
)
_MAX_TEXT_FIELD_CHARS = 1_000
_MAX_POD_CONTAINERS = 50


class _EvidenceFailure(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


@dataclass(frozen=True)
class _Outcome:
    evidence: dict[str, Any]
    status: Literal["success", "insufficient"] = "success"
    error: EvidenceError | None = None


def _validate_namespace(namespace: str, allowed_namespace: str) -> None:
    if not isinstance(namespace, str) or namespace != allowed_namespace:
        raise ValueError("Only the approved Kubernetes namespace is allowed.")


def _validate_name(name: str, *, field: str, dns_label: bool = False) -> None:
    max_length = 63 if dns_label else 253
    pattern = _DNS_LABEL if dns_label else _DNS_SUBDOMAIN
    if (
        not isinstance(name, str)
        or not name
        or len(name) > max_length
        or not pattern.fullmatch(name)
        or (
            not dns_label
            and any(len(part) > 63 or not _DNS_LABEL.fullmatch(part) for part in name.split("."))
        )
    ):
        raise ValueError(f"Invalid Kubernetes {field}.")


def _iso_utc(value: Any) -> str | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        if value.tzinfo is None:
            value = value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
    return str(value)[:64]


def _redact_text(value: str) -> str:
    value = _PRIVATE_KEY.sub("[REDACTED PRIVATE KEY]", value)
    value = _BEARER.sub("Bearer [REDACTED]", value)
    value = _JWT.sub("[REDACTED JWT]", value)
    value = _AWS_KEY.sub("[REDACTED AWS KEY]", value)
    return _SECRET_ASSIGNMENT.sub(r"\1=[REDACTED]", value)


def _bounded_log(value: str | None, *, tail_lines: int, max_bytes: int) -> tuple[str, bool]:
    text = _redact_text(value or "")
    lines = text.splitlines()
    truncated = len(lines) > tail_lines
    if truncated:
        text = "\n".join(lines[-tail_lines:])
    encoded = text.encode("utf-8")
    if len(encoded) > max_bytes:
        text = encoded[-max_bytes:].decode("utf-8", errors="ignore")
        truncated = True
    return text, truncated


def _state_details(state: Any) -> dict[str, Any] | None:
    if state is None:
        return None
    waiting = getattr(state, "waiting", None)
    if waiting is not None:
        return {
            "waiting": {
                "reason": getattr(waiting, "reason", None),
                "message": _redact_text(getattr(waiting, "message", "") or "")[
                    :_MAX_TEXT_FIELD_CHARS
                ],
            }
        }
    running = getattr(state, "running", None)
    if running is not None:
        return {"running": {"started_at": _iso_utc(getattr(running, "started_at", None))}}
    terminated = getattr(state, "terminated", None)
    if terminated is not None:
        message = _redact_text(getattr(terminated, "message", "") or "")
        return {
            "terminated": {
                "exit_code": getattr(terminated, "exit_code", None),
                "signal": getattr(terminated, "signal", None),
                "reason": getattr(terminated, "reason", None),
                "message": message[:_MAX_TEXT_FIELD_CHARS],
                "started_at": _iso_utc(getattr(terminated, "started_at", None)),
                "finished_at": _iso_utc(getattr(terminated, "finished_at", None)),
            }
        }
    return None


def _probe_details(probe: Any) -> dict[str, Any] | None:
    """Return bounded, non-secret probe configuration useful for diagnosis."""
    if probe is None:
        return None

    action = None
    for attribute, action_name in (
        ("http_get", "http_get"),
        ("tcp_socket", "tcp_socket"),
        ("grpc", "grpc"),
        ("exec", "exec"),
    ):
        candidate = getattr(probe, attribute, None)
        if candidate is not None:
            action = {"type": action_name}
            if action_name == "http_get":
                action.update(
                    {
                        "path": _redact_text(
                            getattr(candidate, "path", "") or ""
                        )[:256],
                        "port": getattr(candidate, "port", None),
                        "scheme": getattr(candidate, "scheme", None),
                    }
                )
            elif action_name == "tcp_socket":
                action["port"] = getattr(candidate, "port", None)
            elif action_name == "grpc":
                action["port"] = getattr(candidate, "port", None)
            # Deliberately omit exec commands, HTTP headers and action hosts.
            break

    return {
        "action": action,
        "initial_delay_seconds": getattr(probe, "initial_delay_seconds", None),
        "timeout_seconds": getattr(probe, "timeout_seconds", None),
        "period_seconds": getattr(probe, "period_seconds", None),
        "success_threshold": getattr(probe, "success_threshold", None),
        "failure_threshold": getattr(probe, "failure_threshold", None),
    }


def _api_error_details(exc: ApiException) -> tuple[str, str]:
    status = exc.status
    if status == 401:
        return (
            "AUTHENTICATION_FAILED",
            "Kubernetes authentication failed; refresh the kubeconfig or ServiceAccount token.",
        )
    if status == 403:
        return (
            "FORBIDDEN",
            "The Kubernetes ServiceAccount is not authorized for this read operation.",
        )
    if status == 404:
        return "NOT_FOUND", "The requested Kubernetes resource was not found."
    if status in (408, 504):
        return "API_TIMEOUT", "The Kubernetes API request timed out."
    if status == 429:
        return "API_RATE_LIMITED", "The Kubernetes API is temporarily rate limiting requests."
    if isinstance(status, int) and status >= 500:
        return "API_UNAVAILABLE", "The Kubernetes API returned a service error."
    return "KUBERNETES_API_ERROR", "The Kubernetes API could not complete the request."


def _network_error_details(
    exc: BaseException,
) -> tuple[str, str]:
    if isinstance(exc, (TimeoutError, socket.timeout, Urllib3TimeoutError)):
        return "API_TIMEOUT", "The Kubernetes API request timed out."
    return "API_UNAVAILABLE", "The Kubernetes API could not be reached."


class KubernetesTools:
    """Bounded Kubernetes reads using shared API clients."""

    def __init__(self, api: KubernetesAPI, settings: KubernetesSettings) -> None:
        self._api = api
        self._settings = settings
        self._request_timeout = settings.request_timeout

    def as_mapping(self) -> dict[str, Callable[..., EvidenceResponse]]:
        return {
            "get_pod_details": self.get_pod_details,
            "get_container_logs": self.get_container_logs,
            "get_pod_events": self.get_pod_events,
            "get_deployment_details": self.get_deployment_details,
        }

    def _resource(self, kind: str, namespace: str, name: str) -> Resource:
        return Resource(kind=kind, namespace=namespace, name=name)

    def _response(
        self,
        tool_name: str,
        resource: Resource,
        *,
        status: Literal["success", "error", "insufficient"],
        evidence: dict[str, Any] | None = None,
        error: EvidenceError | None = None,
    ) -> EvidenceResponse:
        return EvidenceResponse(
            tool_name=tool_name,
            status=status,
            resource=resource,
            evidence=evidence or {},
            source="kubernetes_api",
            collected_at=datetime.now(timezone.utc),
            error=error,
        )

    def _run(
        self,
        tool_name: str,
        resource: Resource,
        operation: Callable[[], _Outcome],
    ) -> EvidenceResponse:
        try:
            outcome = operation()
        except _EvidenceFailure as exc:
            return self._response(
                tool_name,
                resource,
                status="error",
                error=EvidenceError(code=exc.code, message=exc.message),
            )
        except ApiException as exc:
            code, message = _api_error_details(exc)
            _LOGGER.warning(
                "Kubernetes API request failed (tool=%s, error_code=%s)",
                tool_name,
                code,
            )
            return self._response(
                tool_name,
                resource,
                status="error",
                error=EvidenceError(code=code, message=message),
            )
        except (Urllib3HTTPError, OSError, TimeoutError) as exc:
            code, message = _network_error_details(exc)
            _LOGGER.warning(
                "Kubernetes API request failed (tool=%s, error_code=%s)",
                tool_name,
                code,
            )
            return self._response(
                tool_name,
                resource,
                status="error",
                error=EvidenceError(code=code, message=message),
            )
        return self._response(
            tool_name,
            resource,
            status=outcome.status,
            evidence=outcome.evidence,
            error=outcome.error,
        )

    def get_pod_details(self, *, namespace: str, pod_name: str) -> EvidenceResponse:
        _validate_namespace(namespace, self._settings.allowed_namespace)
        _validate_name(pod_name, field="pod name")
        resource = self._resource("Pod", namespace, pod_name)

        def collect() -> _Outcome:
            pod = self._api.core_v1.read_namespaced_pod(
                name=pod_name,
                namespace=namespace,
                _request_timeout=self._request_timeout,
            )
            metadata = getattr(pod, "metadata", None)
            spec = getattr(pod, "spec", None)
            status = getattr(pod, "status", None)
            conditions = [
                {
                    "type": getattr(condition, "type", None),
                    "status": getattr(condition, "status", None),
                    "reason": getattr(condition, "reason", None),
                    "message": _redact_text(getattr(condition, "message", "") or "")[
                        :_MAX_TEXT_FIELD_CHARS
                    ],
                    "last_transition_time": _iso_utc(
                        getattr(condition, "last_transition_time", None)
                    ),
                }
                for condition in (getattr(status, "conditions", None) or [])[:50]
            ]
            spec_containers = getattr(spec, "containers", None) or []
            init_containers = getattr(spec, "init_containers", None) or []
            container_statuses = {
                item.name: item
                for item in (getattr(status, "container_statuses", None) or [])
                if getattr(item, "name", None)
            }
            init_statuses = {
                item.name: item
                for item in (getattr(status, "init_container_statuses", None) or [])
                if getattr(item, "name", None)
            }

            def container_evidence(
                container: Any, container_status: Any, kind: str
            ) -> dict[str, Any]:
                resources = getattr(container, "resources", None)
                requests = getattr(resources, "requests", None) or {}
                limits = getattr(resources, "limits", None) or {}
                return {
                    "name": getattr(container, "name", None),
                    "container_type": kind,
                    "image": (getattr(container, "image", None) or "")[:512],
                    "startup_probe": _probe_details(
                        getattr(container, "startup_probe", None)
                    ),
                    "liveness_probe": _probe_details(
                        getattr(container, "liveness_probe", None)
                    ),
                    "readiness_probe": _probe_details(
                        getattr(container, "readiness_probe", None)
                    ),
                    "ready": getattr(container_status, "ready", None),
                    "restart_count": getattr(container_status, "restart_count", 0),
                    "state": _state_details(getattr(container_status, "state", None)),
                    "last_termination_state": _state_details(
                        getattr(container_status, "last_state", None)
                    ),
                    "resources": {
                        "requests": {
                            str(key)[:128]: str(value)[:128]
                            for key, value in list(requests.items())[:50]
                        },
                        "limits": {
                            str(key)[:128]: str(value)[:128]
                            for key, value in list(limits.items())[:50]
                        },
                    },
                }

            all_containers = [
                *(
                    container_evidence(
                        item, container_statuses.get(getattr(item, "name", "")), "application"
                    )
                    for item in spec_containers
                ),
                *(
                    container_evidence(
                        item, init_statuses.get(getattr(item, "name", "")), "init"
                    )
                    for item in init_containers
                ),
            ]
            return _Outcome(
                {
                    "pod_name": getattr(metadata, "name", pod_name),
                    "namespace": getattr(metadata, "namespace", namespace),
                    "phase": getattr(status, "phase", None),
                    "conditions": conditions,
                    "pod_ip": getattr(status, "pod_ip", None),
                    "node_name": getattr(spec, "node_name", None),
                    "containers": all_containers[:_MAX_POD_CONTAINERS],
                    "containers_truncated": len(all_containers) > _MAX_POD_CONTAINERS,
                    "pod_start_time": _iso_utc(getattr(status, "start_time", None)),
                }
            )

        return self._run("get_pod_details", resource, collect)

    def get_container_logs(
        self,
        *,
        namespace: str,
        pod_name: str,
        container_name: str,
        tail_lines: int,
    ) -> EvidenceResponse:
        _validate_namespace(namespace, self._settings.allowed_namespace)
        _validate_name(pod_name, field="pod name")
        _validate_name(container_name, field="container name", dns_label=True)
        if type(tail_lines) is not int or not 1 <= tail_lines <= self._settings.max_log_lines:
            raise ValueError("tail_lines exceeds the configured limit.")
        resource = self._resource("Pod", namespace, pod_name)

        def collect() -> _Outcome:
            pod = self._api.core_v1.read_namespaced_pod(
                name=pod_name,
                namespace=namespace,
                _request_timeout=self._request_timeout,
            )
            spec = getattr(pod, "spec", None)
            containers = getattr(spec, "containers", None) or []
            if not any(getattr(item, "name", None) == container_name for item in containers):
                raise _EvidenceFailure(
                    "CONTAINER_NOT_FOUND", "The requested container was not found in the pod."
                )
            statuses = getattr(getattr(pod, "status", None), "container_statuses", None) or []
            container_status = next(
                (item for item in statuses if getattr(item, "name", None) == container_name),
                None,
            )
            if container_status is None:
                raise _EvidenceFailure(
                    "CONTAINER_NOT_STARTED",
                    "The requested container has not started, so no logs are available.",
                )

            restart_count = max(0, getattr(container_status, "restart_count", 0) or 0)
            state = getattr(container_status, "state", None)
            waiting = getattr(state, "waiting", None)
            if waiting is not None and restart_count == 0:
                raise _EvidenceFailure(
                    "CONTAINER_NOT_STARTED",
                    "The requested container has not started, so no logs are available.",
                )

            def request_log(*, previous: bool) -> str:
                return self._api.core_v1.read_namespaced_pod_log(
                    name=pod_name,
                    namespace=namespace,
                    container=container_name,
                    tail_lines=tail_lines,
                    previous=previous,
                    timestamps=True,
                    _request_timeout=self._request_timeout,
                )

            current_raw: str | None
            current_status = "available"
            current_error: dict[str, str] | None = None
            try:
                current_raw = request_log(previous=False)
            except ApiException as exc:
                if exc.status not in (400, 404):
                    raise
                if restart_count == 0:
                    raise _EvidenceFailure(
                        "CONTAINER_NOT_STARTED",
                        "Current container logs are not available because the container has not started.",
                    ) from exc
                current_raw = None
                current_status = "unavailable"
                current_error = {
                    "code": "CURRENT_LOGS_UNAVAILABLE",
                    "message": "Current container logs are not available.",
                }

            previous_raw: str | None = None
            previous_status = "not_applicable"
            previous_error: dict[str, str] | None = None
            if restart_count > 0:
                previous_status = "available"
                try:
                    previous_raw = request_log(previous=True)
                except ApiException as exc:
                    if exc.status not in (400, 404):
                        raise
                    previous_status = "unavailable"
                    previous_error = {
                        "code": "PREVIOUS_LOGS_UNAVAILABLE",
                        "message": "Previous container logs are not available.",
                    }

            if current_raw is None and previous_raw is None:
                raise _EvidenceFailure(
                    "LOGS_UNAVAILABLE",
                    "Neither current nor previous container logs are available.",
                )
            current_text, current_truncated = _bounded_log(
                current_raw,
                tail_lines=tail_lines,
                max_bytes=self._settings.max_log_bytes,
            )
            previous_text, previous_truncated = _bounded_log(
                previous_raw,
                tail_lines=tail_lines,
                max_bytes=self._settings.max_log_bytes,
            )
            evidence: dict[str, Any] = {
                "container_name": container_name,
                "tail_lines_requested": tail_lines,
                "current_logs": current_text if current_raw is not None else None,
                "current_logs_status": current_status,
                "current_logs_truncated": current_truncated,
                "previous_logs": previous_text if previous_raw is not None else None,
                "previous_logs_status": previous_status,
                "previous_logs_truncated": previous_truncated,
            }
            if current_error is not None:
                evidence["current_logs_error"] = current_error
            if previous_error is not None:
                evidence["previous_logs_error"] = previous_error
            return _Outcome(evidence)

        return self._run("get_container_logs", resource, collect)

    def get_pod_events(self, *, namespace: str, pod_name: str) -> EvidenceResponse:
        _validate_namespace(namespace, self._settings.allowed_namespace)
        _validate_name(pod_name, field="pod name")
        resource = self._resource("Pod", namespace, pod_name)

        def collect() -> _Outcome:
            result = self._api.core_v1.list_namespaced_event(
                namespace=namespace,
                field_selector=(
                    f"involvedObject.name={pod_name},involvedObject.kind=Pod"
                ),
                limit=self._settings.max_events + 1,
                _request_timeout=self._request_timeout,
            )
            items = getattr(result, "items", None) or []
            items = sorted(
                items,
                key=lambda item: _iso_utc(
                    getattr(item, "last_timestamp", None)
                    or getattr(item, "event_time", None)
                    or getattr(getattr(item, "metadata", None), "creation_timestamp", None)
                )
                or "",
                reverse=True,
            )
            event_items = []
            for event in items[: self._settings.max_events]:
                source = getattr(event, "source", None)
                series = getattr(event, "series", None)
                event_items.append(
                    {
                        "type": getattr(event, "type", None),
                        "reason": (
                            getattr(event, "reason", None)[:128]
                            if getattr(event, "reason", None)
                            else None
                        ),
                        "message": _redact_text(getattr(event, "message", "") or "")[
                            :_MAX_TEXT_FIELD_CHARS
                        ],
                        "source": {
                            "component": (
                                getattr(source, "component", None)[:253]
                                if getattr(source, "component", None)
                                else None
                            ),
                            "host": (
                                getattr(source, "host", None)[:253]
                                if getattr(source, "host", None)
                                else None
                            ),
                            "reporting_component": (
                                getattr(event, "reporting_component", None)[:253]
                                if getattr(event, "reporting_component", None)
                                else None
                            ),
                        },
                        "count": getattr(event, "count", None)
                        if getattr(event, "count", None) is not None
                        else getattr(series, "count", None),
                        "first_timestamp": _iso_utc(
                            getattr(event, "first_timestamp", None)
                        ),
                        "last_timestamp": _iso_utc(
                            getattr(event, "last_timestamp", None)
                            or getattr(event, "event_time", None)
                            or getattr(getattr(event, "metadata", None), "creation_timestamp", None)
                        ),
                    }
                )
            evidence = {
                "events": event_items,
                "events_truncated": len(items) > self._settings.max_events,
            }
            if not event_items:
                evidence["message"] = "No matching events were found for this pod."
                return _Outcome(evidence, status="insufficient")
            return _Outcome(evidence)

        return self._run("get_pod_events", resource, collect)

    def get_deployment_details(
        self, *, namespace: str, deployment_name: str
    ) -> EvidenceResponse:
        _validate_namespace(namespace, self._settings.allowed_namespace)
        _validate_name(deployment_name, field="deployment name")
        resource = self._resource("Deployment", namespace, deployment_name)

        def collect() -> _Outcome:
            deployment = self._api.apps_v1.read_namespaced_deployment(
                name=deployment_name,
                namespace=namespace,
                _request_timeout=self._request_timeout,
            )
            metadata = getattr(deployment, "metadata", None)
            spec = getattr(deployment, "spec", None)
            status = getattr(deployment, "status", None)
            strategy = getattr(spec, "strategy", None)
            rolling_update = getattr(strategy, "rolling_update", None)
            selector = getattr(spec, "selector", None)
            conditions = [
                {
                    "type": getattr(condition, "type", None),
                    "status": getattr(condition, "status", None),
                    "reason": getattr(condition, "reason", None),
                    "message": _redact_text(getattr(condition, "message", "") or "")[
                        :_MAX_TEXT_FIELD_CHARS
                    ],
                    "last_update_time": _iso_utc(
                        getattr(condition, "last_update_time", None)
                    ),
                    "last_transition_time": _iso_utc(
                        getattr(condition, "last_transition_time", None)
                    ),
                }
                for condition in (getattr(status, "conditions", None) or [])[:50]
            ]
            selector_string = self._selector_string(selector)
            evidence: dict[str, Any] = {
                "deployment_name": getattr(metadata, "name", deployment_name),
                "namespace": getattr(metadata, "namespace", namespace),
                "desired_replicas": getattr(spec, "replicas", None),
                "ready_replicas": getattr(status, "ready_replicas", 0) or 0,
                "available_replicas": getattr(status, "available_replicas", 0) or 0,
                "updated_replicas": getattr(status, "updated_replicas", 0) or 0,
                "unavailable_replicas": getattr(status, "unavailable_replicas", 0) or 0,
                "conditions": conditions,
                "strategy": {
                    "type": getattr(strategy, "type", None),
                    "rolling_update": {
                        "max_surge": getattr(rolling_update, "max_surge", None),
                        "max_unavailable": getattr(
                            rolling_update, "max_unavailable", None
                        ),
                    }
                    if rolling_update is not None
                    else None,
                },
                "selector": {
                    "match_labels": {
                        str(key)[:253]: str(value)[:63]
                        for key, value in list(
                            (getattr(selector, "match_labels", None) or {}).items()
                        )[:50]
                    },
                    "match_expressions": [
                        {
                            "key": (getattr(expression, "key", None) or "")[:253],
                            "operator": getattr(expression, "operator", None),
                            "values": [
                                str(value)[:63]
                                for value in (getattr(expression, "values", None) or [])[:20]
                            ],
                        }
                        for expression in (
                            getattr(selector, "match_expressions", None) or []
                        )[:50]
                    ],
                },
            }
            if not selector_string or not getattr(metadata, "uid", None):
                evidence["associated_replicasets"] = []
                evidence["replicasets_status"] = "unavailable"
                return _Outcome(
                    evidence,
                    status="insufficient",
                    error=EvidenceError(
                        code="REPLICASET_LOOKUP_UNAVAILABLE",
                        message="Deployment selector or UID is unavailable for ReplicaSet lookup.",
                    ),
                )

            try:
                replica_set_list = self._api.apps_v1.list_namespaced_replica_set(
                    namespace=namespace,
                    label_selector=selector_string,
                    limit=self._settings.max_replicasets + 1,
                    _request_timeout=self._request_timeout,
                )
            except ApiException as exc:
                code, message = _api_error_details(exc)
                evidence["associated_replicasets"] = []
                evidence["replicasets_status"] = "error"
                return _Outcome(
                    evidence,
                    status="insufficient",
                    error=EvidenceError(code=code, message=message),
                )

            deployment_uid = metadata.uid
            associated = [
                item
                for item in (getattr(replica_set_list, "items", None) or [])
                if any(
                    getattr(owner, "uid", None) == deployment_uid
                    and getattr(owner, "kind", None) == "Deployment"
                    for owner in (getattr(getattr(item, "metadata", None), "owner_references", None) or [])
                )
            ]
            replicasets = []
            for item in associated[: self._settings.max_replicasets]:
                rs_metadata = getattr(item, "metadata", None)
                rs_spec = getattr(item, "spec", None)
                rs_status = getattr(item, "status", None)
                replicasets.append(
                    {
                        "name": getattr(rs_metadata, "name", None),
                        "desired_replicas": getattr(rs_spec, "replicas", None),
                        "current_replicas": getattr(rs_status, "replicas", 0) or 0,
                        "ready_replicas": getattr(rs_status, "ready_replicas", 0) or 0,
                        "available_replicas": getattr(rs_status, "available_replicas", 0) or 0,
                    }
                )
            evidence["associated_replicasets"] = replicasets
            evidence["replicasets_status"] = "available"
            evidence["replicasets_truncated"] = (
                len(associated) > self._settings.max_replicasets
            )
            return _Outcome(evidence)

        return self._run("get_deployment_details", resource, collect)

    @staticmethod
    def _selector_string(selector: Any) -> str:
        if selector is None:
            return ""
        parts = [
            f"{key}={value}"
            for key, value in sorted((getattr(selector, "match_labels", None) or {}).items())
        ]
        operators = {
            "In": "in",
            "NotIn": "notin",
        }
        for expression in getattr(selector, "match_expressions", None) or []:
            key = getattr(expression, "key", None)
            operator = getattr(expression, "operator", None)
            values = getattr(expression, "values", None) or []
            if operator in operators and values:
                parts.append(f"{key} {operators[operator]} ({','.join(values)})")
            elif operator == "Exists":
                parts.append(str(key))
            elif operator == "DoesNotExist":
                parts.append(f"!{key}")
            else:
                return ""
        return ",".join(parts)
