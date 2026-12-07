"""Read-only Kubernetes evidence collection for the incident investigator."""

from .client import (
    KubernetesAPI,
    KubernetesConfigurationError,
    KubernetesSettings,
    get_kubernetes_api,
)
from .discovery import (
    KubernetesDiscoveryError,
    discover_kubernetes_resources,
    verify_kubernetes_resource,
)
from .registry import build_kubernetes_tool_registry
from .tools import KubernetesTools
from .operations import KubernetesOperationalTools

__all__ = [
    "KubernetesAPI",
    "KubernetesConfigurationError",
    "KubernetesDiscoveryError",
    "KubernetesSettings",
    "KubernetesOperationalTools",
    "KubernetesTools",
    "build_kubernetes_tool_registry",
    "discover_kubernetes_resources",
    "get_kubernetes_api",
    "verify_kubernetes_resource",
]
