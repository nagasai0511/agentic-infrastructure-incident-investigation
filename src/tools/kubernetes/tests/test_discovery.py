from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kubernetes.client.exceptions import ApiException

from src.agent.state import Resource
from src.tools.kubernetes import (
    KubernetesAPI,
    KubernetesDiscoveryError,
    KubernetesSettings,
    discover_kubernetes_resources,
    verify_kubernetes_resource,
)

NAMESPACE = "online-boutique"


def obj(**values):
    return SimpleNamespace(**values)


def make_api():
    core_v1 = Mock()
    apps_v1 = Mock()
    api = KubernetesAPI(
        core_v1=core_v1,
        apps_v1=apps_v1,
        authorization_v1=Mock(),
        api_client=Mock(),
    )
    return api, core_v1, apps_v1


def test_discovery_returns_bounded_pod_and_deployment_evidence():
    api, core_v1, apps_v1 = make_api()
    pod = obj(
        metadata=obj(
            name="frontend-123",
            namespace=NAMESPACE,
            labels={"app": "frontend", "private-label": "ignored"},
        ),
        spec=obj(node_name="worker-1"),
        status=obj(
            phase="Pending",
            conditions=[
                obj(
                    type="PodScheduled",
                    status="False",
                    reason="Unschedulable",
                    message="Insufficient cpu password=event-secret",
                )
            ],
            container_statuses=[
                obj(
                    name="server",
                    ready=False,
                    restart_count=2,
                    state=obj(
                        waiting=obj(
                            reason="CrashLoopBackOff",
                            message="container is restarting",
                        )
                    ),
                    last_state=obj(terminated=obj(reason="OOMKilled")),
                )
            ],
        ),
    )
    deployment = obj(
        metadata=obj(name="frontend", namespace=NAMESPACE),
        spec=obj(
            replicas=2,
            selector=obj(match_labels={"app": "frontend"}),
        ),
        status=obj(
            ready_replicas=1,
            available_replicas=1,
            updated_replicas=2,
            conditions=[],
        ),
    )
    event = obj(
        involved_object=obj(kind="Pod", name="frontend-123"),
        type="Warning",
        reason="FailedScheduling",
        message="Insufficient cpu",
        count=3,
        event_time=None,
        last_timestamp=None,
        first_timestamp=None,
    )
    core_v1.list_namespaced_pod.return_value.items = [pod]
    core_v1.list_namespaced_event.return_value.items = [event]
    apps_v1.list_namespaced_deployment.return_value.items = [deployment]
    settings = KubernetesSettings(allowed_namespace=NAMESPACE)

    candidates = discover_kubernetes_resources(settings=settings, api=api)

    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    assert set(by_id) == {"Pod/frontend-123", "Deployment/frontend"}
    pod_evidence = by_id["Pod/frontend-123"].evidence
    assert pod_evidence["phase"] == "Pending"
    assert pod_evidence["containers"][0]["waiting_reason"] == "CrashLoopBackOff"
    assert pod_evidence["containers"][0]["termination_reason"] == "OOMKilled"
    assert pod_evidence["matching_deployments"] == ["frontend"]
    assert pod_evidence["events"][0]["reason"] == "FailedScheduling"
    assert "event-secret" not in pod_evidence["events"][0]["message"]
    assert pod_evidence["labels"] == {"app": "frontend"}
    assert by_id["Deployment/frontend"].evidence["ready_replicas"] == 1
    assert core_v1.list_namespaced_pod.call_args.kwargs["namespace"] == NAMESPACE
    assert apps_v1.list_namespaced_deployment.call_args.kwargs["namespace"] == NAMESPACE
    assert core_v1.list_namespaced_event.call_args.kwargs["namespace"] == NAMESPACE


def test_discovery_errors_are_sanitized_and_explicit():
    api, core_v1, _ = make_api()
    core_v1.list_namespaced_pod.side_effect = ApiException(
        status=403,
        reason="private token=should-not-be-returned",
    )

    with pytest.raises(KubernetesDiscoveryError) as raised:
        discover_kubernetes_resources(
            settings=KubernetesSettings(allowed_namespace=NAMESPACE),
            api=api,
        )

    assert raised.value.code == "FORBIDDEN"
    assert "should-not-be-returned" not in str(raised.value)


@pytest.mark.parametrize(
    ("failure", "expected_code"),
    [
        (TimeoutError("secret=private-value"), "API_TIMEOUT"),
        (ApiException(status=503, reason="credential=private-value"), "API_UNAVAILABLE"),
    ],
)
def test_discovery_reports_api_timeout_and_unavailable(failure, expected_code):
    api, core_v1, _ = make_api()
    core_v1.list_namespaced_pod.side_effect = failure

    with pytest.raises(KubernetesDiscoveryError) as raised:
        discover_kubernetes_resources(
            settings=KubernetesSettings(allowed_namespace=NAMESPACE),
            api=api,
        )

    assert raised.value.code == expected_code
    assert "private-value" not in str(raised.value)


def test_settings_reject_nonapproved_namespace():
    with pytest.raises(ValueError, match="Only online-boutique"):
        KubernetesSettings(allowed_namespace="default")


def test_manual_resource_verification_uses_existing_read_tool():
    api, core_v1, _ = make_api()
    core_v1.read_namespaced_pod.return_value = obj(
        metadata=obj(name="frontend-123", namespace=NAMESPACE),
        spec=obj(node_name=None, containers=[], init_containers=[]),
        status=obj(
            phase="Running",
            conditions=[],
            pod_ip=None,
            start_time=None,
            container_statuses=[],
            init_container_statuses=[],
        ),
    )

    response = verify_kubernetes_resource(
        Resource(kind="Pod", namespace=NAMESPACE, name="frontend-123"),
        settings=KubernetesSettings(allowed_namespace=NAMESPACE),
        api=api,
    )

    assert response.status == "success"
    assert response.resource.name == "frontend-123"
    core_v1.read_namespaced_pod.assert_called_once()


def test_manual_resource_verification_rejects_other_namespace():
    api, core_v1, _ = make_api()
    with pytest.raises(ValueError, match="approved Kubernetes namespace"):
        verify_kubernetes_resource(
            Resource(kind="Pod", namespace="default", name="frontend-123"),
            settings=KubernetesSettings(allowed_namespace=NAMESPACE),
            api=api,
        )
    core_v1.read_namespaced_pod.assert_not_called()
