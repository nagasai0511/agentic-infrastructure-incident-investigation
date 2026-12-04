from unittest.mock import ANY, Mock

import pytest
from kubernetes.config.config_exception import ConfigException

import src.tools.kubernetes.client as kubernetes_client
from src.tools.kubernetes import (
    KubernetesConfigurationError,
    KubernetesSettings,
    get_kubernetes_api,
)

NAMESPACE = "online-boutique"


def test_settings_read_explicit_kubeconfig_and_bound_limits():
    settings = KubernetesSettings.from_environment(
        {
            "KUBECONFIG_PATH": "~/.kube/agent-config",
            "KUBERNETES_ALLOWED_NAMESPACE": NAMESPACE,
            "KUBERNETES_CONNECT_TIMEOUT_SECONDS": "7",
            "KUBERNETES_READ_TIMEOUT_SECONDS": "25",
            "KUBERNETES_MAX_LOG_LINES": "120",
        }
    )

    assert settings.kubeconfig_path.endswith("/.kube/agent-config")
    assert settings.request_timeout == (7.0, 25.0)
    assert settings.max_log_lines == 120


@pytest.mark.parametrize(
    "environment",
    [
        {"KUBERNETES_ALLOWED_NAMESPACE": "default"},
        {"KUBERNETES_CONNECT_TIMEOUT_SECONDS": "0"},
        {"KUBERNETES_READ_TIMEOUT_SECONDS": "nan"},
        {"KUBERNETES_MAX_LOG_LINES": "201"},
        {"KUBERNETES_MAX_LOG_BYTES": "255"},
        {"KUBERNETES_MAX_EVENTS": "101"},
        {"KUBERNETES_MAX_REPLICASETS": "51"},
    ],
)
def test_settings_reject_unsafe_or_invalid_configuration(environment):
    with pytest.raises(ValueError):
        KubernetesSettings.from_environment(environment)


def test_kubeconfig_and_api_objects_are_loaded_once_and_shared(monkeypatch):
    kubernetes_client._load_kubernetes_api.cache_clear()
    monkeypatch.setattr(kubernetes_client.config, "load_kube_config", Mock())
    api_client = object()
    core_api = object()
    apps_api = object()
    authorization_api = object()
    monkeypatch.setattr(kubernetes_client, "ApiClient", Mock(return_value=api_client))
    monkeypatch.setattr(kubernetes_client, "CoreV1Api", Mock(return_value=core_api))
    monkeypatch.setattr(kubernetes_client, "AppsV1Api", Mock(return_value=apps_api))
    monkeypatch.setattr(
        kubernetes_client,
        "AuthorizationV1Api",
        Mock(return_value=authorization_api),
    )
    settings = KubernetesSettings(kubeconfig_path="/tmp/agent-kubeconfig")

    try:
        first = get_kubernetes_api(settings)
        second = get_kubernetes_api(settings)
    finally:
        kubernetes_client._load_kubernetes_api.cache_clear()

    assert first is second
    assert first.core_v1 is core_api
    assert first.apps_v1 is apps_api
    assert first.authorization_v1 is authorization_api
    kubernetes_client.config.load_kube_config.assert_called_once_with(
        config_file="/tmp/agent-kubeconfig",
        client_configuration=ANY,
        persist_config=False,
    )


def test_kubeconfig_errors_are_sanitized(monkeypatch):
    kubernetes_client._load_kubernetes_api.cache_clear()
    monkeypatch.setattr(
        kubernetes_client.config,
        "load_kube_config",
        Mock(side_effect=ConfigException("credential detail")),
    )
    settings = KubernetesSettings(kubeconfig_path="/missing/config")

    with pytest.raises(KubernetesConfigurationError) as raised:
        get_kubernetes_api(settings)

    kubernetes_client._load_kubernetes_api.cache_clear()
    assert "credential detail" not in str(raised.value)
