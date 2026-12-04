"""Kubernetes client configuration for the read-only integration."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass
from functools import lru_cache
from typing import Mapping

from kubernetes import client, config
from kubernetes.client import ApiClient, AppsV1Api, AuthorizationV1Api, CoreV1Api
from kubernetes.config.config_exception import ConfigException

_APPROVED_NAMESPACE = "online-boutique"


class KubernetesConfigurationError(RuntimeError):
    """Kubernetes client configuration or credentials could not be loaded."""


@dataclass(frozen=True)
class KubernetesSettings:
    kubeconfig_path: str | None = None
    allowed_namespace: str = _APPROVED_NAMESPACE
    connect_timeout_seconds: float = 5.0
    read_timeout_seconds: float = 20.0
    max_log_lines: int = 200
    max_log_bytes: int = 16_000
    max_events: int = 50
    max_replicasets: int = 20

    def __post_init__(self) -> None:
        if self.allowed_namespace != _APPROVED_NAMESPACE:
            raise ValueError(
                f"Only {_APPROVED_NAMESPACE} is approved for the initial POC."
            )
        for value in (self.connect_timeout_seconds, self.read_timeout_seconds):
            if not math.isfinite(value) or not 1 <= value <= 300:
                raise ValueError("Kubernetes timeouts must be between 1 and 300 seconds.")
        if type(self.max_log_lines) is not int or not 1 <= self.max_log_lines <= 200:
            raise ValueError("KUBERNETES_MAX_LOG_LINES must be between 1 and 200.")
        if type(self.max_log_bytes) is not int or not 256 <= self.max_log_bytes <= 32_000:
            raise ValueError("KUBERNETES_MAX_LOG_BYTES must be between 256 and 32000.")
        if type(self.max_events) is not int or not 1 <= self.max_events <= 100:
            raise ValueError("KUBERNETES_MAX_EVENTS must be between 1 and 100.")
        if type(self.max_replicasets) is not int or not 1 <= self.max_replicasets <= 50:
            raise ValueError("KUBERNETES_MAX_REPLICASETS must be between 1 and 50.")

    @classmethod
    def from_environment(
        cls, environ: Mapping[str, str] | None = None
    ) -> KubernetesSettings:
        environment = os.environ if environ is None else environ

        def parse_int(name: str, default: int) -> int:
            try:
                return int(environment.get(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} must be an integer.") from exc

        def parse_float(name: str, default: float) -> float:
            try:
                return float(environment.get(name, str(default)))
            except ValueError as exc:
                raise ValueError(f"{name} must be a number.") from exc

        kubeconfig_path = environment.get("KUBECONFIG_PATH", "").strip() or None
        if kubeconfig_path is not None:
            kubeconfig_path = os.path.expanduser(kubeconfig_path)
        allowed_namespace = (
            environment.get("KUBERNETES_ALLOWED_NAMESPACE", _APPROVED_NAMESPACE).strip()
        )
        return cls(
            kubeconfig_path=kubeconfig_path,
            allowed_namespace=allowed_namespace,
            connect_timeout_seconds=parse_float(
                "KUBERNETES_CONNECT_TIMEOUT_SECONDS", 5.0
            ),
            read_timeout_seconds=parse_float("KUBERNETES_READ_TIMEOUT_SECONDS", 20.0),
            max_log_lines=parse_int("KUBERNETES_MAX_LOG_LINES", 200),
            max_log_bytes=parse_int("KUBERNETES_MAX_LOG_BYTES", 16_000),
            max_events=parse_int("KUBERNETES_MAX_EVENTS", 50),
            max_replicasets=parse_int("KUBERNETES_MAX_REPLICASETS", 20),
        )

    @property
    def request_timeout(self) -> tuple[float, float]:
        return (self.connect_timeout_seconds, self.read_timeout_seconds)


@dataclass(frozen=True)
class KubernetesAPI:
    """Reusable API objects backed by one shared ApiClient."""

    core_v1: CoreV1Api
    apps_v1: AppsV1Api
    authorization_v1: AuthorizationV1Api
    api_client: ApiClient


@lru_cache(maxsize=4)
def _load_kubernetes_api(settings: KubernetesSettings) -> KubernetesAPI:
    configuration = client.Configuration()
    try:
        config.load_kube_config(
            config_file=settings.kubeconfig_path,
            client_configuration=configuration,
            persist_config=False,
        )
    except (ConfigException, OSError):
        raise KubernetesConfigurationError(
            "Unable to load Kubernetes kubeconfig; check KUBECONFIG_PATH or "
            "the Agent VM's default kubeconfig."
        ) from None

    api_client = ApiClient(configuration=configuration)
    return KubernetesAPI(
        core_v1=CoreV1Api(api_client),
        apps_v1=AppsV1Api(api_client),
        authorization_v1=AuthorizationV1Api(api_client),
        api_client=api_client,
    )


def get_kubernetes_api(
    settings: KubernetesSettings | None = None,
) -> KubernetesAPI:
    """Load and cache API objects so tool calls reuse the same connection pool."""
    return _load_kubernetes_api(settings or KubernetesSettings.from_environment())
