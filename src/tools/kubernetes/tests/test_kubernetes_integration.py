"""Opt-in, non-destructive checks against the configured K3s cluster."""

import os

import pytest
from kubernetes.client import V1ResourceAttributes, V1SelfSubjectAccessReview
from kubernetes.client import V1SelfSubjectAccessReviewSpec

from src.tools.kubernetes import (
    KubernetesSettings,
    KubernetesTools,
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
    for pod in result.items:
        for status in pod.status.container_statuses or []:
            if status.state and status.state.running:
                return pod, status.name
    pytest.skip("No running pod with a running container exists in online-boutique.")


def test_read_running_pod_details_and_container_logs(cluster):
    _, _, tools = cluster
    pod, container_name = running_pod(cluster)

    details = tools.get_pod_details(namespace=NAMESPACE, pod_name=pod.metadata.name)
    logs = tools.get_container_logs(
        namespace=NAMESPACE,
        pod_name=pod.metadata.name,
        container_name=container_name,
        tail_lines=20,
    )

    assert details.status == "success"
    assert details.evidence["phase"] == "Running"
    assert logs.status == "success"
    assert logs.evidence["container_name"] == container_name


def test_read_pod_events(cluster):
    _, _, tools = cluster
    pod, _ = running_pod(cluster)

    response = tools.get_pod_events(namespace=NAMESPACE, pod_name=pod.metadata.name)

    assert response.status in {"success", "insufficient"}
    assert isinstance(response.evidence["events"], list)


def test_read_deployment_details(cluster):
    settings, api, tools = cluster
    deployments = api.apps_v1.list_namespaced_deployment(
        namespace=NAMESPACE,
        limit=20,
        _request_timeout=settings.request_timeout,
    )
    if not deployments.items:
        pytest.skip("No deployment exists in online-boutique.")

    response = tools.get_deployment_details(
        namespace=NAMESPACE,
        deployment_name=deployments.items[0].metadata.name,
    )

    assert response.status in {"success", "insufficient"}
    assert "desired_replicas" in response.evidence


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
        ("list", "nodes", "", None),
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
