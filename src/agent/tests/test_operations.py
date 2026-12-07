from datetime import datetime, timezone

from src.agent.operations import collect_operational_report
from src.agent.state import EvidenceResponse, IntentClassification, Resource

NOW = datetime.now(timezone.utc)
NAMESPACE = "online-boutique"


def classification(intent):
    return IntentClassification(
        intent=intent,
        resource_kind="Cluster" if intent == "CLUSTER_HEALTH" else "Pod",
        resource_name=None,
        namespace=NAMESPACE,
        requested_information=["status"],
        filters={},
        confidence="high",
        rationale="Clear status request.",
        clarification_question=None,
    )


def response(tool_name, kind, evidence, *, status="success", error=None):
    return EvidenceResponse(
        tool_name=tool_name,
        status=status,
        resource=Resource(
            kind=kind,
            namespace="cluster" if kind == "NodeList" else NAMESPACE,
            name="all",
        ),
        evidence=evidence,
        source="kubernetes_api",
        collected_at=NOW,
        error=error,
    )


class MockOperationalTools:
    def __init__(self, *, node_error=False):
        self.calls = []
        self.node_error = node_error

    def list_pods(self, **filters):
        self.calls.append(("pods", filters))
        return response(
            "list_pods",
            "PodList",
            {
                "items": [
                    {
                        "name": "checkout-1",
                        "node": "worker-1",
                        "phase": "Running",
                        "ready": False,
                        "restart_count": 5,
                        "containers": [
                            {
                                "name": "checkout",
                                "waiting_reason": "CrashLoopBackOff",
                                "termination_reason": None,
                            }
                        ],
                    }
                ],
                "returned": 1,
                "truncated": False,
            },
        )

    def list_deployments(self, **filters):
        self.calls.append(("deployments", filters))
        return response(
            "list_deployments",
            "DeploymentList",
            {
                "items": [
                    {
                        "name": "checkout",
                        "desired": 3,
                        "ready": 2,
                        "available": 2,
                        "unavailable": 1,
                    }
                ],
                "returned": 1,
                "truncated": False,
            },
        )

    def list_nodes(self):
        self.calls.append(("nodes", {}))
        if self.node_error:
            return response(
                "list_nodes",
                "NodeList",
                {},
                status="error",
                error={"code": "FORBIDDEN", "message": "Node list is not authorized."},
            )
        return response(
            "list_nodes",
            "NodeList",
            {
                "items": [
                    {
                        "name": "worker-1",
                        "ready": False,
                        "pressures": {
                            "MemoryPressure": "True",
                            "DiskPressure": "False",
                            "PIDPressure": "False",
                            "NetworkUnavailable": "NotReported",
                        },
                    }
                ],
                "returned": 1,
                "truncated": False,
            },
        )

    def list_warning_events(self, **filters):
        self.calls.append(("events", filters))
        return response(
            "list_warning_events",
            "WarningEventList",
            {
                "items": [
                    {
                        "reason": "FailedScheduling",
                        "message": "Insufficient cpu",
                        "resource_kind": "Pod",
                        "resource_name": "checkout-1",
                    }
                ],
                "returned": 1,
                "truncated": False,
            },
        )


def test_pod_status_collects_only_pods_and_groups_rows_by_node():
    tools = MockOperationalTools()

    report = collect_operational_report(classification("POD_STATUS"), tools)

    assert [call[0] for call in tools.calls] == ["pods"]
    assert report.summary["pods"]["total"] == 1
    assert report.summary["pods"]["by_node"][0]["node"] == "worker-1"
    assert report.summary["pods"]["not_ready"] == 1
    assert report.summary["pods"]["with_restart_activity"] == 1
    assert report.summary["pods"]["issues"][0]["container_issues"][0][
        "waiting_reason"
    ] == "CrashLoopBackOff"


def test_deployment_status_does_not_invoke_pods_nodes_events_or_rag():
    tools = MockOperationalTools()

    report = collect_operational_report(classification("DEPLOYMENT_STATUS"), tools)

    assert [call[0] for call in tools.calls] == ["deployments"]
    assert report.summary["deployments"]["unavailable"] == 1


def test_cluster_health_aggregates_live_counts_and_attention_sources():
    tools = MockOperationalTools()

    report = collect_operational_report(classification("CLUSTER_HEALTH"), tools)

    assert [call[0] for call in tools.calls] == [
        "pods",
        "deployments",
        "nodes",
        "events",
    ]
    assert report.summary["collection_complete"] is True
    assert report.summary["overall_health"].startswith("Attention required")
    assert report.summary["nodes"]["not_ready"] == 1
    assert report.summary["warning_events"][0]["reason"] == "FailedScheduling"
    assert report.collected_at.utcoffset().total_seconds() == 0


def test_node_permission_failure_yields_partial_health_not_false_healthy():
    tools = MockOperationalTools(node_error=True)

    report = collect_operational_report(classification("CLUSTER_HEALTH"), tools)

    assert report.summary["collection_complete"] is False
    assert report.summary["overall_health"].startswith("Partial")
    assert report.summary["collection_errors"][0]["code"] == "FORBIDDEN"


def test_resource_overview_does_not_claim_utilization():
    tools = MockOperationalTools()

    report = collect_operational_report(classification("RESOURCE_OVERVIEW"), tools)

    assert tools.calls[-1][0] == "events"
    assert report.summary["nodes"]["utilization_available"] is False
