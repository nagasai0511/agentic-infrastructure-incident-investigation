"""Adapters for registering the concrete Kubernetes tools with the agent."""

from src.agent.tools import ToolRegistry

from .client import KubernetesAPI, KubernetesSettings, get_kubernetes_api
from .tools import KubernetesTools


def build_kubernetes_tool_registry(
    *,
    settings: KubernetesSettings | None = None,
    api: KubernetesAPI | None = None,
) -> ToolRegistry:
    """Create one registry backed by a shared, read-only Kubernetes API client."""
    resolved_settings = settings or KubernetesSettings.from_environment()
    resolved_api = api or get_kubernetes_api(resolved_settings)
    tools = KubernetesTools(resolved_api, resolved_settings)
    return ToolRegistry(
        tools.as_mapping(),
        approved_namespace=resolved_settings.allowed_namespace,
        max_log_lines=resolved_settings.max_log_lines,
    )
