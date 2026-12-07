"""Aggregate structured Kubernetes evidence for operational status requests."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from .state import (
    AssistantIntent,
    IntentClassification,
    OperationalReport,
    EvidenceResponse,
)
from src.tools.kubernetes.operations import KubernetesOperationalTools


def collect_operational_report(
    classification: IntentClassification,
    tools: KubernetesOperationalTools,
) -> OperationalReport:
    """Collect only the bounded read-only sources needed for an intent."""
    namespace = classification.namespace or "online-boutique"
    intent = classification.intent
    filters = classification.filters
    evidence: list[EvidenceResponse] = []
    if intent in {"POD_STATUS", "CLUSTER_HEALTH", "RESOURCE_OVERVIEW"}:
        evidence.append(
            tools.list_pods(
                namespace=namespace,
                node_name=filters.node_name,
                phase=filters.pod_phase,
                not_running=filters.not_running,
                minimum_restarts=filters.minimum_restarts,
            )
        )
    if intent in {"DEPLOYMENT_STATUS", "CLUSTER_HEALTH", "RESOURCE_OVERVIEW"}:
        evidence.append(tools.list_deployments(namespace=namespace))
    if intent in {"CLUSTER_HEALTH", "RESOURCE_OVERVIEW"}:
        evidence.append(tools.list_nodes())
        evidence.append(tools.list_warning_events(namespace=namespace))
    if intent == "NODE_STATUS":
        evidence.append(tools.list_nodes())

    _filter_named_resource(evidence, classification)
    summary = _summarize(intent, evidence)
    summary["requested_information"] = classification.requested_information
    return OperationalReport(
        intent=intent,
        summary=summary,
        evidence=evidence,
        collected_at=datetime.now(timezone.utc),
    )


def _filter_named_resource(
    evidence: list[EvidenceResponse],
    classification: IntentClassification,
) -> None:
    name = classification.resource_name
    if not name:
        return
    for response in evidence:
        if response.status != "success":
            continue
        if response.resource.kind == "PodList":
            response.evidence["items"] = [
                item
                for item in response.evidence.get("items", [])
                if item.get("name") == name
            ]
            response.evidence["returned"] = len(response.evidence["items"])
        elif response.resource.kind == "DeploymentList":
            response.evidence["items"] = [
                item
                for item in response.evidence.get("items", [])
                if item.get("name") == name
            ]
            response.evidence["returned"] = len(response.evidence["items"])
        elif response.resource.kind == "NodeList":
            response.evidence["items"] = [
                item
                for item in response.evidence.get("items", [])
                if item.get("name") == name
            ]
            response.evidence["returned"] = len(response.evidence["items"])


def _items(evidence: list[EvidenceResponse], kind: str) -> list[dict[str, Any]]:
    for response in evidence:
        if response.resource.kind == kind and response.status == "success":
            return response.evidence.get("items", [])
    return []


def _summarize(
    intent: AssistantIntent,
    evidence: list[EvidenceResponse],
) -> dict[str, Any]:
    pods = _items(evidence, "PodList")
    deployments = _items(evidence, "DeploymentList")
    nodes = _items(evidence, "NodeList")
    warnings = _items(evidence, "WarningEventList")
    errors = [
        {
            "source": response.tool_name,
            "code": response.error.code if response.error else "UNKNOWN",
            "message": response.error.message if response.error else "Collection failed.",
        }
        for response in evidence
        if response.status != "success"
    ]

    pod_phase_counts = {
        phase: sum(pod.get("phase") == phase for pod in pods)
        for phase in ("Running", "Pending", "Failed", "Succeeded", "Unknown")
    }
    not_ready_pods = [pod for pod in pods if not pod.get("ready", False)]
    restarted_pods = [pod for pod in pods if (pod.get("restart_count") or 0) > 0]
    pods_by_node: dict[str, list[dict[str, Any]]] = {}
    for pod in pods:
        node = pod.get("node") or "Unassigned"
        pods_by_node.setdefault(node, []).append(
            {
                "pod": pod.get("name"),
                "status": pod.get("phase"),
                "ready": pod.get("ready"),
                "restarts": pod.get("restart_count", 0),
            }
        )
    pod_issues = [
        {
            "pod": pod.get("name"),
            "node": pod.get("node"),
            "phase": pod.get("phase"),
            "ready": pod.get("ready"),
            "restarts": pod.get("restart_count", 0),
            "container_issues": [
                {
                    "container": container.get("name"),
                    "waiting_reason": container.get("waiting_reason"),
                    "termination_reason": container.get("termination_reason"),
                }
                for container in pod.get("containers", [])
                if container.get("waiting_reason")
                or container.get("termination_reason")
            ],
        }
        for pod in pods
        if not pod.get("ready", False)
        or (pod.get("restart_count") or 0) > 0
        or any(
            container.get("waiting_reason") or container.get("termination_reason")
            for container in pod.get("containers", [])
        )
    ]
    unavailable_deployments = [
        deployment
        for deployment in deployments
        if (deployment.get("unavailable") or 0) > 0
    ]
    not_ready_nodes = [node for node in nodes if not node.get("ready", False)]
    pressure_nodes = [
        {
            "node": node.get("name"),
            "pressures": {
                condition: status
                for condition, status in node.get("pressures", {}).items()
                if status not in {"False", "NotReported"}
            },
        }
        for node in nodes
        if any(
            status not in {"False", "NotReported"}
            for status in node.get("pressures", {}).values()
        )
    ]
    summary: dict[str, Any] = {
        "pods": {
            "total": len(pods),
            "by_phase": pod_phase_counts,
            "not_ready": len(not_ready_pods),
            "with_restart_activity": len(restarted_pods),
            "rows": pods,
            "by_node": [
                {"node": node, **pod}
                for node, rows in sorted(pods_by_node.items())
                for pod in rows
            ],
            "issues": pod_issues,
        },
        "deployments": {
            "total": len(deployments),
            "unavailable": len(unavailable_deployments),
            "rows": deployments,
            "issues": unavailable_deployments,
        },
        "nodes": {
            "total": len(nodes),
            "ready": sum(node.get("ready", False) for node in nodes),
            "not_ready": len(not_ready_nodes),
            "rows": nodes,
            "issues": [
                {
                    "node": node.get("name"),
                    "ready": node.get("ready"),
                    "pressures": node.get("pressures"),
                }
                for node in not_ready_nodes
            ]
            + pressure_nodes,
            "utilization_available": False,
        },
        "warning_events": warnings,
        "collection_errors": errors,
    }
    if intent == "CLUSTER_HEALTH":
        expected_kinds = {"PodList", "DeploymentList", "NodeList", "WarningEventList"}
        available_kinds = {
            response.resource.kind
            for response in evidence
            if response.status == "success"
        }
        complete = (
            not errors
            and expected_kinds.issubset(available_kinds)
            and all(not response.evidence.get("truncated", False) for response in evidence)
        )
        has_issues = bool(
            pod_issues
            or unavailable_deployments
            or not_ready_nodes
            or pressure_nodes
            or warnings
        )
        if not complete:
            health = "Partial: one or more data sources could not be collected completely."
        elif has_issues:
            health = "Attention required based on collected status and warning events."
        else:
            health = (
                "No issues detected in collected evidence. CPU and memory utilization "
                "were not measured."
            )
        summary["overall_health"] = health
        summary["collection_complete"] = complete
    return summary
