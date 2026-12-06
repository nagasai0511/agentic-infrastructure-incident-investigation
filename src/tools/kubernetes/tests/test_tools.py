from datetime import datetime, timezone
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from kubernetes.client.exceptions import ApiException

from src.agent.state import EvidenceResponse, ToolCall
from src.agent.tools import ToolRegistry
from src.tools.kubernetes import (
    KubernetesAPI,
    KubernetesSettings,
    KubernetesTools,
    build_kubernetes_tool_registry,
)

NAMESPACE = "online-boutique"
POD_NAME = "checkout"
CONTAINER_NAME = "server"
UTC_TIME = datetime(2026, 12, 4, 10, 0, tzinfo=timezone.utc)


def obj(**values):
    return SimpleNamespace(**values)


def settings(**overrides):
    values = {"allowed_namespace": NAMESPACE}
    values.update(overrides)
    return KubernetesSettings(**values)


def make_pod(
    *,
    name=POD_NAME,
    namespace=NAMESPACE,
    restart_count=0,
    state=None,
    containers=None,
):
    container = obj(
        name=CONTAINER_NAME,
        image="example.invalid/checkout:1",
        resources=obj(
            requests={"cpu": "100m", "memory": "64Mi"},
            limits={"cpu": "500m", "memory": "256Mi"},
        ),
    )
    return obj(
        metadata=obj(name=name, namespace=namespace, uid="pod-uid"),
        spec=obj(
            node_name="worker-1",
            containers=containers if containers is not None else [container],
            init_containers=[],
        ),
        status=obj(
            phase="Running",
            conditions=[
                obj(
                    type="Ready",
                    status="True",
                    reason=None,
                    message="Ready",
                    last_transition_time=UTC_TIME,
                )
            ],
            pod_ip="10.0.0.8",
            start_time=UTC_TIME,
            container_statuses=[
                obj(
                    name=CONTAINER_NAME,
                    ready=True,
                    restart_count=restart_count,
                    state=state or obj(running=obj(started_at=UTC_TIME)),
                    last_state=obj(
                        terminated=obj(
                            exit_code=137,
                            signal=9,
                            reason="OOMKilled",
                            message="container was killed",
                            started_at=UTC_TIME,
                            finished_at=UTC_TIME,
                        )
                    ),
                )
            ],
            init_container_statuses=[],
        ),
    )


def make_tools():
    core_v1 = Mock()
    apps_v1 = Mock()
    api = KubernetesAPI(
        core_v1=core_v1,
        apps_v1=apps_v1,
        authorization_v1=Mock(),
        api_client=Mock(),
    )
    return KubernetesTools(api, settings()), api, core_v1, apps_v1


def test_pod_details_serialize_conditions_container_states_and_limits():
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.return_value = make_pod()

    response = tools.get_pod_details(namespace=NAMESPACE, pod_name=POD_NAME)

    assert response.status == "success"
    assert response.source == "kubernetes_api"
    assert response.resource.model_dump() == {
        "kind": "Pod",
        "namespace": NAMESPACE,
        "name": POD_NAME,
    }
    assert response.collected_at.tzinfo is not None
    assert response.collected_at.utcoffset().total_seconds() == 0
    assert response.evidence["phase"] == "Running"
    assert response.evidence["pod_start_time"] == "2026-12-04T10:00:00Z"
    container = response.evidence["containers"][0]
    assert container["ready"] is True
    assert container["restart_count"] == 0
    assert container["last_termination_state"]["terminated"]["reason"] == "OOMKilled"
    assert container["last_termination_state"]["terminated"]["exit_code"] == 137
    assert container["resources"]["limits"]["memory"] == "256Mi"
    assert core_v1.read_namespaced_pod.call_args.kwargs["_request_timeout"] == (5.0, 20.0)


@pytest.mark.parametrize(
    ("status_code", "error_code"),
    [
        (401, "AUTHENTICATION_FAILED"),
        (403, "FORBIDDEN"),
        (404, "NOT_FOUND"),
        (503, "API_UNAVAILABLE"),
    ],
)
def test_api_errors_are_mapped_to_safe_evidence(status_code, error_code, caplog):
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.side_effect = ApiException(
        status=status_code,
        reason="sensitive server response with token=do-not-return",
    )

    response = tools.get_pod_details(namespace=NAMESPACE, pod_name=POD_NAME)

    assert response.status == "error"
    assert response.error.code == error_code
    assert "do-not-return" not in response.error.message
    assert response.evidence == {}
    assert "tool=get_pod_details" in caplog.text
    assert f"error_code={error_code}" in caplog.text


def test_network_timeout_is_reported_without_raw_exception_details():
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.side_effect = TimeoutError("internal timeout detail")

    response = tools.get_pod_details(namespace=NAMESPACE, pod_name=POD_NAME)

    assert response.status == "error"
    assert response.error.code == "API_TIMEOUT"
    assert "internal timeout detail" not in response.error.message


@pytest.mark.parametrize(
    ("namespace", "pod_name"),
    [
        ("kube-system", POD_NAME),
        (NAMESPACE, "../checkout"),
        (NAMESPACE, "A" * 254),
    ],
)
def test_invalid_namespace_or_pod_name_is_rejected_before_api_call(namespace, pod_name):
    tools, _, core_v1, _ = make_tools()

    with pytest.raises(ValueError):
        tools.get_pod_details(namespace=namespace, pod_name=pod_name)

    core_v1.read_namespaced_pod.assert_not_called()


def test_logs_include_current_and_previous_restarts_and_redact_credentials():
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.return_value = make_pod(
        restart_count=2,
        state=obj(waiting=obj(reason="CrashLoopBackOff", message="retrying")),
    )
    core_v1.read_namespaced_pod_log.side_effect = [
        "oldest\nsafe line\npassword=app-pass\nBearer abc.def",
        "previous\nAWS_ACCESS_KEY_ID=AKIAABCDEFGHIJKLMNOP\n"
        "AWS_SECRET_ACCESS_KEY=secret-access-value",
    ]

    response = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=POD_NAME,
        container_name=CONTAINER_NAME,
        tail_lines=3,
    )

    assert response.status == "success"
    assert response.evidence["current_logs_status"] == "available"
    assert response.evidence["previous_logs_status"] == "available"
    assert "oldest" not in response.evidence["current_logs"]
    serialized = str(response.evidence)
    for secret in (
        "app-pass",
        "abc.def",
        "AKIAABCDEFGHIJKLMNOP",
        "secret-access-value",
    ):
        assert secret not in serialized
    assert "[REDACTED]" in serialized
    calls = core_v1.read_namespaced_pod_log.call_args_list
    assert [call.kwargs["previous"] for call in calls] == [False, True]
    assert all(call.kwargs["tail_lines"] == 3 for call in calls)
    assert all(call.kwargs["_request_timeout"] == (5.0, 20.0) for call in calls)


def test_logs_are_byte_bounded_even_if_api_ignores_tail_limit():
    tools, _, core_v1, _ = make_tools()
    tools = KubernetesTools(
        tools._api,
        settings(max_log_bytes=256),
    )
    core_v1.read_namespaced_pod.return_value = make_pod()
    core_v1.read_namespaced_pod_log.return_value = "x" * 2_000

    response = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=POD_NAME,
        container_name=CONTAINER_NAME,
        tail_lines=10,
    )

    assert len(response.evidence["current_logs"].encode("utf-8")) <= 256
    assert response.evidence["current_logs_truncated"] is True


def test_logs_report_missing_container_and_not_started_before_log_request():
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.return_value = make_pod(
        state=obj(waiting=obj(reason="ContainerCreating", message=""))
    )

    response = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=POD_NAME,
        container_name=CONTAINER_NAME,
        tail_lines=5,
    )
    assert response.status == "error"
    assert response.error.code == "CONTAINER_NOT_STARTED"
    core_v1.read_namespaced_pod_log.assert_not_called()

    core_v1.read_namespaced_pod.return_value = make_pod(containers=[])
    missing = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=POD_NAME,
        container_name=CONTAINER_NAME,
        tail_lines=5,
    )
    assert missing.error.code == "CONTAINER_NOT_FOUND"
    core_v1.read_namespaced_pod_log.assert_not_called()


def test_previous_logs_unavailable_is_reported_explicitly():
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.return_value = make_pod(restart_count=1)
    core_v1.read_namespaced_pod_log.side_effect = [
        "current logs",
        ApiException(status=400, reason="private response"),
    ]

    response = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=POD_NAME,
        container_name=CONTAINER_NAME,
        tail_lines=10,
    )

    assert response.status == "success"
    assert response.evidence["current_logs"] == "current logs"
    assert response.evidence["previous_logs_status"] == "unavailable"
    assert response.evidence["previous_logs_error"]["code"] == "PREVIOUS_LOGS_UNAVAILABLE"
    assert "private response" not in str(response.evidence)


def test_empty_container_logs_are_successful_structured_evidence():
    tools, _, core_v1, _ = make_tools()
    core_v1.read_namespaced_pod.return_value = make_pod()
    core_v1.read_namespaced_pod_log.return_value = ""

    response = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=POD_NAME,
        container_name=CONTAINER_NAME,
        tail_lines=10,
    )

    assert response.status == "success"
    assert response.error is None
    assert response.evidence["container_name"] == CONTAINER_NAME
    assert response.evidence["current_logs"] == ""
    assert response.evidence["current_logs_status"] == "available"
    assert EvidenceResponse.model_validate(response.model_dump(mode="json"))


def test_events_are_filtered_bounded_serialized_and_redacted():
    tools, _, core_v1, _ = make_tools()
    core_v1.list_namespaced_event.return_value = obj(
        items=[
            obj(
                type="Warning",
                reason="BackOff",
                message="password=event-pass",
                source=obj(component="kubelet", host="worker-1"),
                reporting_component="kubelet",
                count=3,
                series=None,
                first_timestamp=UTC_TIME,
                last_timestamp=UTC_TIME,
                event_time=None,
                metadata=obj(creation_timestamp=UTC_TIME),
            )
        ]
    )

    response = tools.get_pod_events(namespace=NAMESPACE, pod_name=POD_NAME)

    assert response.status == "success"
    assert response.evidence["events"][0]["reason"] == "BackOff"
    assert response.evidence["events"][0]["count"] == 3
    assert "event-pass" not in str(response.evidence)
    kwargs = core_v1.list_namespaced_event.call_args.kwargs
    assert kwargs["namespace"] == NAMESPACE
    assert kwargs["field_selector"] == "involvedObject.name=checkout,involvedObject.kind=Pod"
    assert kwargs["limit"] == 51


def test_no_events_is_insufficient_not_successful_empty_evidence():
    tools, _, core_v1, _ = make_tools()
    core_v1.list_namespaced_event.return_value = obj(items=[])

    response = tools.get_pod_events(namespace=NAMESPACE, pod_name=POD_NAME)

    assert response.status == "insufficient"
    assert response.error is None
    assert response.evidence["events"] == []
    assert "No matching events" in response.evidence["message"]


def test_event_list_is_capped_and_reports_truncation():
    tools, api, core_v1, _ = make_tools()
    tools = KubernetesTools(api, settings(max_events=1))
    core_v1.list_namespaced_event.return_value = obj(
        items=[
            obj(
                type="Warning",
                reason=f"Reason{index}",
                message="bounded",
                source=None,
                reporting_component=None,
                count=1,
                series=None,
                first_timestamp=UTC_TIME,
                last_timestamp=UTC_TIME,
                event_time=None,
                metadata=obj(creation_timestamp=UTC_TIME),
            )
            for index in range(3)
        ]
    )

    response = tools.get_pod_events(namespace=NAMESPACE, pod_name=POD_NAME)

    assert len(response.evidence["events"]) == 1
    assert response.evidence["events_truncated"] is True
    assert core_v1.list_namespaced_event.call_args.kwargs["limit"] == 2


def test_deployment_details_include_only_owned_replicasets():
    tools, _, _, apps_v1 = make_tools()
    deployment = obj(
        metadata=obj(name="checkout", namespace=NAMESPACE, uid="deployment-uid"),
        spec=obj(
            replicas=3,
            selector=obj(
                match_labels={"app": "checkout"},
                match_expressions=[
                    obj(key="tier", operator="In", values=["frontend", "api"])
                ],
            ),
            strategy=obj(type="RollingUpdate", rolling_update=obj(max_surge="25%", max_unavailable=0)),
        ),
        status=obj(
            ready_replicas=2,
            available_replicas=2,
            updated_replicas=3,
            unavailable_replicas=1,
            conditions=[
                obj(
                    type="Available",
                    status="False",
                    reason="MinimumReplicasUnavailable",
                    message="Waiting",
                    last_update_time=UTC_TIME,
                    last_transition_time=UTC_TIME,
                )
            ],
        ),
    )
    owned_rs = obj(
        metadata=obj(
            name="checkout-abc",
            owner_references=[obj(uid="deployment-uid", kind="Deployment")],
        ),
        spec=obj(replicas=3),
        status=obj(replicas=3, ready_replicas=2, available_replicas=2),
    )
    unrelated_rs = obj(
        metadata=obj(
            name="other-checkout",
            owner_references=[obj(uid="other-uid", kind="Deployment")],
        ),
        spec=obj(replicas=1),
        status=obj(replicas=1, ready_replicas=1, available_replicas=1),
    )
    apps_v1.read_namespaced_deployment.return_value = deployment
    apps_v1.list_namespaced_replica_set.return_value = obj(items=[owned_rs, unrelated_rs])

    response = tools.get_deployment_details(
        namespace=NAMESPACE,
        deployment_name="checkout",
    )

    assert response.status == "success"
    assert response.evidence["desired_replicas"] == 3
    assert response.evidence["ready_replicas"] == 2
    assert response.evidence["conditions"][0]["reason"] == "MinimumReplicasUnavailable"
    assert [item["name"] for item in response.evidence["associated_replicasets"]] == [
        "checkout-abc"
    ]
    selector_call = apps_v1.list_namespaced_replica_set.call_args.kwargs
    assert selector_call["label_selector"] == "app=checkout,tier in (frontend,api)"
    assert selector_call["namespace"] == NAMESPACE


def test_deployment_replica_set_rbac_failure_is_explicit_partial_evidence():
    tools, _, _, apps_v1 = make_tools()
    apps_v1.read_namespaced_deployment.return_value = obj(
        metadata=obj(name="checkout", namespace=NAMESPACE, uid="deployment-uid"),
        spec=obj(
            replicas=1,
            selector=obj(match_labels={"app": "checkout"}, match_expressions=[]),
            strategy=None,
        ),
        status=obj(
            ready_replicas=1,
            available_replicas=1,
            updated_replicas=1,
            unavailable_replicas=0,
            conditions=[],
        ),
    )
    apps_v1.list_namespaced_replica_set.side_effect = ApiException(
        status=403, reason="do not expose this"
    )

    response = tools.get_deployment_details(
        namespace=NAMESPACE,
        deployment_name="checkout",
    )

    assert response.status == "insufficient"
    assert response.error.code == "FORBIDDEN"
    assert response.evidence["ready_replicas"] == 1
    assert response.evidence["associated_replicasets"] == []
    assert "do not expose this" not in str(response.evidence)


def test_invalid_deployment_name_is_rejected_before_api_request():
    tools, _, _, apps_v1 = make_tools()

    with pytest.raises(ValueError, match="deployment name"):
        tools.get_deployment_details(
            namespace=NAMESPACE,
            deployment_name="../frontend",
        )

    apps_v1.read_namespaced_deployment.assert_not_called()


def test_registry_registers_only_approved_read_tools_and_prevalidates_calls():
    api = KubernetesAPI(
        core_v1=Mock(),
        apps_v1=Mock(),
        authorization_v1=Mock(),
        api_client=Mock(),
    )
    registry = build_kubernetes_tool_registry(settings=settings(), api=api)

    assert set(registry.registered_tools) == {
        "get_pod_details",
        "get_container_logs",
        "get_pod_events",
        "get_deployment_details",
    }
    api.core_v1.read_namespaced_pod.return_value = make_pod()
    result = registry.invoke(
        ToolCall(
            tool_name="get_pod_details",
            arguments={"namespace": NAMESPACE, "pod_name": POD_NAME},
        )
    )
    assert result.status == "success"
    api.core_v1.read_namespaced_pod.assert_called_once()
    with pytest.raises(ValueError):
        registry.invoke(
            ToolCall(
                tool_name="get_pod_details",
                arguments={"namespace": "kube-system", "pod_name": POD_NAME},
            )
        )
    assert api.core_v1.read_namespaced_pod.call_count == 1
    with pytest.raises(ValueError):
        registry.invoke(
            ToolCall(
                tool_name="get_container_logs",
                arguments={
                    "namespace": NAMESPACE,
                    "pod_name": POD_NAME,
                    "container_name": CONTAINER_NAME,
                    "tail_lines": True,
                },
            )
        )
    api.core_v1.read_namespaced_pod_log.assert_not_called()
    with pytest.raises(ValueError, match="Unapproved tools"):
        ToolRegistry(
            {"delete_pod": Mock()},
            approved_namespace=NAMESPACE,
            max_log_lines=200,
        )


@pytest.mark.parametrize(
    ("arguments", "expected_error"),
    [
        (
            {
                "namespace": NAMESPACE,
                "pod_name": POD_NAME,
                "container_name": "bad/name",
                "tail_lines": 10,
            },
            "container name",
        ),
        (
            {
                "namespace": NAMESPACE,
                "pod_name": POD_NAME,
                "container_name": CONTAINER_NAME,
                "tail_lines": 201,
            },
            "tail_lines",
        ),
    ],
)
def test_logs_validate_inputs_before_api_requests(arguments, expected_error):
    tools, _, core_v1, _ = make_tools()

    with pytest.raises(ValueError, match=expected_error):
        tools.get_container_logs(**arguments)

    core_v1.read_namespaced_pod.assert_not_called()
