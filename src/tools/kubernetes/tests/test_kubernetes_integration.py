"""Opt-in, non-destructive checks against the configured K3s cluster."""

import os
import re
from pathlib import Path

import pytest
from kubernetes import client, config
from kubernetes.client import V1ResourceAttributes, V1SelfSubjectAccessReview
from kubernetes.client import V1SelfSubjectAccessReviewSpec

from src.agent.state import EvidenceResponse
from src.tools.kubernetes import (
    KubernetesOperationalTools,
    KubernetesSettings,
    KubernetesTools,
    discover_kubernetes_resources,
    get_kubernetes_api,
)

pytestmark = pytest.mark.integration
if os.environ.get("KUBERNETES_INTEGRATION_TESTS") != "1":
    pytest.skip(
        "Set KUBERNETES_INTEGRATION_TESTS=1 to run live Kubernetes checks.",
        allow_module_level=True,
    )

NAMESPACE = "online-boutique"


@pytest.fixture(scope="module")
def cluster():
    settings = KubernetesSettings.from_environment()
    api = get_kubernetes_api(settings)
    return settings, api, KubernetesTools(api, settings)


def running_pod(cluster):
    settings, api, _ = cluster
    result = api.core_v1.list_namespaced_pod(
        namespace=NAMESPACE,
        field_selector="status.phase=Running",
        limit=50,
        _request_timeout=settings.request_timeout,
    )
    candidates = sorted(
        result.items,
        key=lambda pod: not (getattr(pod.metadata, "name", "") or "").startswith(
            "frontend"
        ),
    )
    for pod in candidates:
        for status in pod.status.container_statuses or []:
            if status.state and status.state.running:
                return pod, status.name
    pytest.skip("No running pod with a running container exists in online-boutique.")


def test_resource_discovery_live_is_namespace_scoped_and_bounded(cluster):
    settings, api, _ = cluster

    candidates = discover_kubernetes_resources(settings=settings, api=api)

    assert candidates
    assert len(candidates) <= 150
    assert all(
        candidate.resource.namespace == NAMESPACE
        and candidate.resource.kind in {"Pod", "Deployment"}
        for candidate in candidates
    )


def test_operational_inventory_live_reads_are_bounded(cluster):
    settings, api, _ = cluster
    tools = KubernetesOperationalTools(api, settings)

    pods = tools.list_pods()
    deployments = tools.list_deployments()
    nodes = tools.list_nodes()
    warnings = tools.list_warning_events()

    assert pods.status == "success"
    assert len(pods.evidence["items"]) <= 500
    assert all(
        item["namespace"] == NAMESPACE
        for item in pods.evidence["items"]
    )
    assert deployments.status == "success"
    assert len(deployments.evidence["items"]) <= 500
    assert nodes.status == "success", (
        "Apply the separately reviewed node-readonly RBAC manifest before "
        "running node inventory integration tests."
    )
    assert len(nodes.evidence["items"]) <= 500
    assert nodes.evidence["utilization_available"] is False
    assert warnings.status == "success"
    assert len(warnings.evidence["items"]) <= settings.max_events


def assert_evidence_contract(response, *, tool_name, kind, name):
    assert isinstance(response, EvidenceResponse)
    assert response.tool_name == tool_name
    assert response.status in {"success", "insufficient"}
    assert response.resource.kind == kind
    assert response.resource.namespace == NAMESPACE
    assert response.resource.name == name
    assert response.source == "kubernetes_api"
    assert response.collected_at.tzinfo is not None
    assert response.collected_at.utcoffset().total_seconds() == 0
    EvidenceResponse.model_validate(response.model_dump(mode="json"))
    if response.status == "success":
        assert response.error is None
    elif response.error is not None:
        assert response.error.code
        assert response.error.message


def test_kubeconfig_uses_expected_context_and_validates_tls_ca():
    kubeconfig = Path.home() / ".kube" / "config"
    contexts, active = config.list_kube_config_contexts(config_file=str(kubeconfig))
    assert active is not None
    assert active["name"] == "agent-investigator"

    configuration = client.Configuration()
    config.load_kube_config(
        config_file=str(kubeconfig),
        client_configuration=configuration,
        persist_config=False,
    )
    assert configuration.host.startswith("https://")
    assert configuration.verify_ssl is True
    assert configuration.ssl_ca_cert
    assert Path(configuration.ssl_ca_cert).is_file()
    assert contexts


def test_read_running_pod_details_and_container_logs(cluster):
    settings, _, tools = cluster
    pod, container_name = running_pod(cluster)
    pod_name = pod.metadata.name

    details = tools.get_pod_details(namespace=NAMESPACE, pod_name=pod_name)
    assert_evidence_contract(
        details,
        tool_name="get_pod_details",
        kind="Pod",
        name=pod_name,
    )
    assert details.status == "success"
    assert details.evidence["phase"] == "Running"
    assert isinstance(details.evidence["conditions"], list)
    containers = details.evidence["containers"]
    assert containers
    selected_container = next(
        item for item in containers if item["name"] == container_name
    )
    assert isinstance(selected_container["ready"], bool)
    assert isinstance(selected_container["restart_count"], int)
    assert selected_container["image"]
    assert set(selected_container["resources"]) == {"requests", "limits"}

    logs = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=pod_name,
        container_name=container_name,
        tail_lines=20,
    )
    assert_evidence_contract(
        logs,
        tool_name="get_container_logs",
        kind="Pod",
        name=pod_name,
    )
    assert logs.status == "success"
    assert logs.evidence["container_name"] == container_name
    assert logs.evidence["tail_lines_requested"] == 20
    log_text = "\n".join(
        value or ""
        for value in (
            logs.evidence["current_logs"],
            logs.evidence["previous_logs"],
        )
    )
    assert len(log_text.encode("utf-8")) <= 2 * settings.max_log_bytes
    credential_pattern = re.compile(
        r"(?i)(?:\bBearer\s+\S+|(?:password|passwd|token|secret|"
        r"api[_ -]?key|authorization|aws_secret_access_key|"
        r"aws_access_key_id)\s*[:=]\s*\S+|"
        r"\b(?:AKIA|ASIA|ABSK)[A-Z0-9/+=_-]{12,}\b|"
        r"-----BEGIN [A-Z ]*PRIVATE KEY-----)"
    )
    assert not credential_pattern.search(log_text)


def test_read_pod_events(cluster):
    settings, _, tools = cluster
    pod, _ = running_pod(cluster)

    response = tools.get_pod_events(namespace=NAMESPACE, pod_name=pod.metadata.name)

    assert_evidence_contract(
        response,
        tool_name="get_pod_events",
        kind="Pod",
        name=pod.metadata.name,
    )
    events = response.evidence["events"]
    assert len(events) <= settings.max_events
    if events:
        assert response.status == "success"
        assert all(
            "reason" in item
            and "message" in item
            and "type" in item
            and "last_timestamp" in item
            for item in events
        )
    else:
        assert response.status == "insufficient"
        assert response.error is None


def test_read_deployment_details(cluster):
    settings, api, tools = cluster
    deployments = api.apps_v1.list_namespaced_deployment(
        namespace=NAMESPACE,
        limit=20,
        _request_timeout=settings.request_timeout,
    )
    candidates = sorted(
        deployments.items,
        key=lambda deployment: not (
            getattr(deployment.metadata, "name", "") or ""
        ).startswith("frontend"),
    )
    if not candidates:
        pytest.skip("No deployment exists in online-boutique.")

    deployment_name = candidates[0].metadata.name
    response = tools.get_deployment_details(
        namespace=NAMESPACE,
        deployment_name=deployment_name,
    )

    assert_evidence_contract(
        response,
        tool_name="get_deployment_details",
        kind="Deployment",
        name=deployment_name,
    )
    assert response.status == "success"
    assert isinstance(response.evidence["desired_replicas"], int)
    assert isinstance(response.evidence["ready_replicas"], int)
    assert isinstance(response.evidence["available_replicas"], int)
    assert isinstance(response.evidence["conditions"], list)
    assert isinstance(response.evidence["selector"], dict)
    assert isinstance(response.evidence["associated_replicasets"], list)


def test_other_namespace_is_rejected_without_cluster_access(cluster):
    _, _, tools = cluster

    with pytest.raises(ValueError, match="approved Kubernetes namespace"):
        tools.get_pod_details(namespace="default", pod_name="not-read")


def access_allowed(cluster, *, verb, resource, group="", namespace=None, subresource=None):
    settings, api, _ = cluster
    review = V1SelfSubjectAccessReview(
        spec=V1SelfSubjectAccessReviewSpec(
            resource_attributes=V1ResourceAttributes(
                verb=verb,
                resource=resource,
                group=group,
                namespace=namespace,
                subresource=subresource,
            )
        )
    )
    result = api.authorization_v1.create_self_subject_access_review(
        body=review,
        _request_timeout=settings.request_timeout,
    )
    return bool(result.status and result.status.allowed)


@pytest.mark.parametrize(
    ("verb", "resource", "group", "namespace", "subresource"),
    [
        ("get", "pods", "", NAMESPACE, None),
        ("list", "pods", "", NAMESPACE, None),
        ("get", "pods", "", NAMESPACE, "log"),
        ("get", "events", "", NAMESPACE, None),
        ("list", "events", "", NAMESPACE, None),
        ("get", "deployments", "apps", NAMESPACE, None),
        ("list", "deployments", "apps", NAMESPACE, None),
        ("list", "replicasets", "apps", NAMESPACE, None),
        ("get", "nodes", "", None, None),
        ("list", "nodes", "", None, None),
        ("watch", "nodes", "", None, None),
    ],
)
def test_required_read_permissions_are_granted(
    cluster, verb, resource, group, namespace, subresource
):
    assert access_allowed(
        cluster,
        verb=verb,
        resource=resource,
        group=group,
        namespace=namespace,
        subresource=subresource,
    )


@pytest.mark.parametrize(
    ("verb", "resource", "group", "namespace"),
    [
        ("delete", "pods", "", NAMESPACE),
        ("create", "deployments", "apps", NAMESPACE),
        ("patch", "deployments", "apps", NAMESPACE),
        ("get", "secrets", "", NAMESPACE),
        ("delete", "nodes", "", None),
        ("patch", "nodes", "", None),
        ("list", "secrets", "", None),
    ],
)
def test_write_secret_and_cluster_wide_permissions_are_denied(
    cluster, verb, resource, group, namespace
):
    assert not access_allowed(
        cluster,
        verb=verb,
        resource=resource,
        group=group,
        namespace=namespace,
    )
