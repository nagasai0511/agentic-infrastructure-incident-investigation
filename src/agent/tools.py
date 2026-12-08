"""Validated interface for registered read-only evidence tools."""

import json
import re
import time
from collections.abc import Callable, Mapping
from datetime import datetime, timezone
from typing import Any

from .state import EvidenceResponse, Resource, ToolCall
from .tracing import fingerprint, trace_event

Tool = Callable[..., Mapping[str, Any] | EvidenceResponse]

_ARGUMENTS = {
    "get_pod_details": {"namespace", "pod_name"},
    "get_container_logs": {"namespace", "pod_name", "container_name", "tail_lines"},
    "get_pod_events": {"namespace", "pod_name"},
    "get_deployment_details": {"namespace", "deployment_name"},
}
_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
_CONTAINER_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9]*[a-z0-9])?$")
_POC_NAMESPACE = "online-boutique"


class ToolExecutionError(Exception):
    """Expected failure reported by an injected tool."""


class ToolRegistry:
    def __init__(
        self,
        tools: Mapping[str, Tool],
        *,
        approved_namespace: str,
        max_log_lines: int,
    ) -> None:
        if not approved_namespace or len(approved_namespace) > 63:
            raise ValueError("Invalid approved namespace")
        if not _CONTAINER_NAME.fullmatch(approved_namespace):
            raise ValueError("Invalid approved namespace")
        if approved_namespace != _POC_NAMESPACE:
            raise ValueError(f"Only {_POC_NAMESPACE} is approved for the initial POC")
        if type(max_log_lines) is not int or max_log_lines < 1:
            raise ValueError("max_log_lines must be positive")
        unknown = set(tools) - _ARGUMENTS.keys()
        if unknown:
            raise ValueError(f"Unapproved tools: {', '.join(sorted(unknown))}")
        self._tools = dict(tools)
        self._namespace = approved_namespace
        self._max_log_lines = max_log_lines

    @property
    def approved_namespace(self) -> str:
        return self._namespace

    @property
    def registered_tools(self) -> dict[str, tuple[str, ...]]:
        return {
            name: tuple(sorted(_ARGUMENTS[name]))
            for name in sorted(self._tools)
        }

    @property
    def registered_tool_schemas(self) -> dict[str, dict[str, Any]]:
        """Return the exact JSON argument contract for each available tool."""
        schemas: dict[str, dict[str, Any]] = {}
        for name in sorted(self._tools):
            properties: dict[str, dict[str, Any]] = {}
            for argument in sorted(_ARGUMENTS[name]):
                if argument == "tail_lines":
                    properties[argument] = {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": self._max_log_lines,
                    }
                else:
                    properties[argument] = {"type": "string"}
            schemas[name] = {
                "type": "object",
                "properties": properties,
                "required": sorted(_ARGUMENTS[name]),
                "additionalProperties": False,
            }
        return schemas

    def validate_call(self, call: ToolCall) -> Resource:
        arguments = call.arguments
        if set(arguments) != _ARGUMENTS[call.tool_name]:
            raise ValueError(f"Invalid arguments for {call.tool_name}")
        if arguments["namespace"] != self._namespace:
            raise ValueError("Tool call is outside the approved namespace")
        resource_key = (
            "deployment_name" if call.tool_name == "get_deployment_details" else "pod_name"
        )
        name = arguments[resource_key]
        if (
            not isinstance(name, str)
            or len(name) > 253
            or not _NAME.fullmatch(name)
            or any(
                len(part) > 63 or not _CONTAINER_NAME.fullmatch(part)
                for part in name.split(".")
            )
        ):
            raise ValueError(f"Invalid {resource_key}")
        if call.tool_name == "get_container_logs":
            container = arguments["container_name"]
            lines = arguments["tail_lines"]
            if (
                not isinstance(container, str)
                or len(container) > 63
                or not _CONTAINER_NAME.fullmatch(container)
            ):
                raise ValueError("Invalid container_name")
            if type(lines) is not int or not 1 <= lines <= self._max_log_lines:
                raise ValueError("tail_lines exceeds the configured limit")
        if call.tool_name not in self._tools:
            raise ValueError(f"Tool not registered: {call.tool_name}")

        return Resource(
            kind="Deployment" if resource_key == "deployment_name" else "Pod",
            namespace=self._namespace,
            name=name,
        )

    def invoke(self, call: ToolCall) -> EvidenceResponse:
        resource = self.validate_call(call)
        arguments = call.arguments
        started = time.perf_counter()
        trace_event(
            "kubernetes_tool.request_sent",
            tool_name=call.tool_name,
            resource_kind=resource.kind,
            resource_name=resource.name,
            namespace=resource.namespace,
            arguments_sha256=fingerprint(
                json.dumps(arguments, sort_keys=True, separators=(",", ":"))
            ),
        )
        try:
            response = self._tools[call.tool_name](**arguments)
        except (ToolExecutionError, TimeoutError) as exc:
            result = EvidenceResponse(
                tool_name=call.tool_name,
                status="error",
                resource=resource,
                evidence={},
                source="agent_tool_registry",
                collected_at=datetime.now(timezone.utc),
                error={
                    "code": (
                        "TOOL_TIMEOUT"
                        if isinstance(exc, TimeoutError)
                        else "TOOL_EXECUTION_FAILED"
                    ),
                    "message": "The evidence tool could not complete the request.",
                },
            )
            response = result
        except Exception as exc:
            trace_event(
                "kubernetes_tool.request_failed",
                level=40,
                tool_name=call.tool_name,
                resource_kind=resource.kind,
                resource_name=resource.name,
                namespace=resource.namespace,
                failure_type=type(exc).__name__,
                elapsed_ms=round((time.perf_counter() - started) * 1000),
            )
            raise
        try:
            result = EvidenceResponse.model_validate(response)
            if result.tool_name != call.tool_name or result.resource != resource:
                raise ValueError("Tool response does not match the requested resource")
            if result.status == "error" and result.error is None:
                raise ValueError("Error evidence must include error details")
        except Exception as exc:
            trace_event(
                "kubernetes_tool.response_invalid",
                level=40,
                tool_name=call.tool_name,
                resource_name=resource.name,
                failure_type=type(exc).__name__,
                elapsed_ms=round((time.perf_counter() - started) * 1000),
            )
            raise
        trace_event(
            "kubernetes_tool.response_received",
            tool_name=call.tool_name,
            resource_kind=resource.kind,
            resource_name=resource.name,
            namespace=resource.namespace,
            status=result.status,
            evidence_keys=sorted(str(key) for key in result.evidence.keys())[:50],
            evidence_sha256=fingerprint(result.model_dump_json()),
            error_code=result.error.code if result.error else None,
            elapsed_ms=round((time.perf_counter() - started) * 1000),
        )
        return result
