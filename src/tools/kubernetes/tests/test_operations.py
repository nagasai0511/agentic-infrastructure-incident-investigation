from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import yaml
from kubernetes.client.exceptions import ApiException

from src.tools.kubernetes import (
    KubernetesAPI,
    KubernetesOperationalTools,
    KubernetesSettings,
)

NAMESPACE = "online-boutique"


def obj(**values):
    return SimpleNamespace(**values)


def make_tools():
    core_v1 = Mock()
    apps_v1 = Mock()
    api = KubernetesAPI(
        core_v1=core_v1,
        apps_v1=apps_v1,
        authorization_v1=Mock(),
        api_client=Mock(),
    )
    return KubernetesOperationalTools(
        api,
        KubernetesSettings(allowed_namespace=NAMESPACE),
    ), core_v1, apps_v1


def pod(name, *, phase="Running", node="worker-1", ready=True, restarts=0):
    return obj(
        metadata=obj(name=name, namespace=NAMESPACE),
        spec=obj(node_name=node),
        status=obj(
            phase=phase,
            conditions=[obj(type="Ready", status="True" if ready else "False")],
            container_statuses=[
                obj(
                    name="app",
                    ready=ready,
                    restart_count=restarts,
                    state=obj(
                        waiting=obj(
                            reason="CrashLoopBackOff" if restarts else None,
                            message="retrying password=should-redact",
                        )
                    ),
                    last_state=obj(terminated=None),
                )
            ],
        ),
    )


def test_list_pods_filters_and_returns_operational_status():
    tools, core_v1, _ = make_tools()
    core_v1.list_namespaced_pod.return_value = obj(
        items=[
            pod("pending", phase="Pending", node=None, ready=False),
            pod("restarting", restarts=8, ready=False),
            pod("healthy", node="worker-2"),
        ],
        metadata=obj(_continue=None),
    )

    response = tools.list_pods(
        namespace=NAMESPACE,
        node_name="worker-1",
        minimum_restarts=3,
    )

    assert response.status == "success"
    assert response.resource.kind == "PodList"
    assert response.evidence["returned"] == 1
    item = response.evidence["items"][0]
    assert item["name"] == "restarting"
    assert item["restart_count"] == 8
    assert item["ready"] is False
    assert item["containers"][0]["waiting_reason"] == "CrashLoopBackOff"
    assert "should-redact" not in str(response.evidence)
    assert core_v1.list_namespaced_pod.call_args.kwargs["namespace"] == NAMESPACE
    assert response.collected_at.utcoffset().total_seconds() == 0


def test_list_pods_can_filter_to_nonrunning_phases():
    tools, core_v1, _ = make_tools()
    core_v1.list_namespaced_pod.return_value = obj(
        items=[
            pod("running", phase="Running"),
            pod("pending", phase="Pending", ready=False),
            pod("failed", phase="Failed", ready=False),
        ],
        metadata=obj(_continue=None),
    )

    response = tools.list_pods(namespace=NAMESPACE, not_running=True)

    assert [item["phase"] for item in response.evidence["items"]] == [
        "Pending",
        "Failed",
    ]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"namespace": "default"}, "approved Kubernetes namespace"),
        ({"phase": "Terminating"}, "pod phase"),
        ({"node_name": "bad/node"}, "node name"),
        ({"minimum_restarts": -1}, "minimum_restarts"),
    ],
)
def test_list_pods_rejects_invalid_filters_before_api(kwargs, message):
    tools, core_v1, _ = make_tools()

    with pytest.raises(ValueError, match=message):
        tools.list_pods(**kwargs)

    core_v1.list_namespaced_pod.assert_not_called()


def test_list_deployments_reports_unavailable_replicas():
    tools, _, apps_v1 = make_tools()
    apps_v1.list_namespaced_deployment.return_value = obj(
        items=[
            obj(
                metadata=obj(name="frontend", namespace=NAMESPACE),
                spec=obj(
                    replicas=3,
                    selector=obj(match_labels={"app": "frontend"}),
                ),
                status=obj(
                    ready_replicas=2,
                    available_replicas=1,
                    updated_replicas=2,
                    conditions=[
                        obj(
                            type="Available",
                            status="False",
                            reason="MinimumReplicasUnavailable",
                            message="waiting",
                            last_transition_time=None,
                        )
                    ],
                ),
            )
        ],
        metadata=obj(_continue=None),
    )

    response = tools.list_deployments()

    assert response.status == "success"
    deployment = response.evidence["items"][0]
    assert deployment["desired"] == 3
    assert deployment["ready"] == 2
    assert deployment["available"] == 1
    assert deployment["unavailable"] == 2
    assert deployment["conditions"][0]["reason"] == "MinimumReplicasUnavailable"


def test_list_nodes_reports_readiness_pressures_and_capacity_only():
    tools, core_v1, _ = make_tools()
    core_v1.list_node.return_value = obj(
        items=[
            obj(
                metadata=obj(
                    name="worker-1",
                    labels={
                        "node-role.kubernetes.io/worker": "",
                        "kubernetes.io/hostname": "worker-1",
                    },
                ),
                spec=obj(unschedulable=False),
                status=obj(
                    conditions=[
                        obj(type="Ready", status="False", reason="KubeletNotReady"),
                        obj(type="MemoryPressure", status="True", reason="HighMemory"),
                        obj(type="DiskPressure", status="False", reason=None),
                    ],
                    node_info=obj(kubelet_version="v1.30.0"),
                    capacity={"cpu": "4", "memory": "8Gi"},
                    allocatable={"cpu": "3800m", "memory": "7Gi"},
                ),
            )
        ],
        metadata=obj(_continue=None),
    )

    response = tools.list_nodes()

    assert response.status == "success"
    node = response.evidence["items"][0]
    assert node["ready"] is False
    assert node["pressures"]["MemoryPressure"] == "True"
    assert node["pressures"]["PIDPressure"] == "NotReported"
    assert node["roles"] == ["worker"]
    assert node["kubernetes_version"] == "v1.30.0"
    assert node["capacity"]["memory"] == "8Gi"
    assert response.evidence["utilization_available"] is False
    assert core_v1.list_node.call_args.kwargs["limit"] <= 500


def test_node_forbidden_is_structured_error_without_scope_expansion():
    tools, core_v1, _ = make_tools()
    core_v1.list_node.side_effect = ApiException(
        status=403,
        reason="token=must-not-be-returned",
    )

    response = tools.list_nodes()

    assert response.status == "error"
    assert response.error.code == "FORBIDDEN"
    assert "must-not-be-returned" not in response.error.message
    assert response.resource.namespace == "cluster"


def test_warning_events_are_bounded_and_redacted():
    tools, core_v1, _ = make_tools()
    core_v1.list_namespaced_event.return_value = obj(
        items=[
            obj(
                type="Warning",
                reason="FailedScheduling",
                message="Unschedulable password=private-value",
                count=2,
                involved_object=obj(kind="Pod", name="checkout"),
                event_time=None,
                last_timestamp=None,
                first_timestamp=None,
            )
        ],
        metadata=obj(_continue=None),
    )

    response = tools.list_warning_events()

    assert response.status == "success"
    assert response.evidence["items"][0]["reason"] == "FailedScheduling"
    assert "private-value" not in str(response.evidence)
    assert core_v1.list_namespaced_event.call_args.kwargs["field_selector"] == "type=Warning"


def test_optional_node_rbac_manifest_is_limited_to_read_only_node_access():
    manifest_path = (
        Path(__file__).resolve().parents[4]
        / "deploy"
        / "kubernetes"
        / "agent-investigator-node-readonly-rbac.yaml"
    )
    role, binding = list(yaml.safe_load_all(manifest_path.read_text(encoding="utf-8")))

    assert role["kind"] == "ClusterRole"
    assert role["rules"] == [
        {
            "apiGroups": [""],
            "resources": ["nodes"],
            "verbs": ["get", "list", "watch"],
        }
    ]
    assert binding["kind"] == "ClusterRoleBinding"
    assert binding["roleRef"]["name"] == role["metadata"]["name"]
    assert binding["subjects"] == [
        {
            "kind": "ServiceAccount",
            "name": "agent-investigator",
            "namespace": NAMESPACE,
        }
    ]
