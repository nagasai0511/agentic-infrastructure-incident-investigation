"""Factory for a Bedrock-backed LangGraph investigation workflow."""

from collections.abc import Callable, Sequence
from functools import partial

from .analyst import BedrockAnalyst
from .assistant import build_assistant_graph
from .bedrock import BedrockLLM, BedrockSettings, create_chat_model
from .graph import build_graph
from .intake import BedrockIncidentIntake
from .intent import IntentClassifier
from .nodes import Retriever
from .planner import BedrockPlanner
from .state import EvidenceResponse, Resource, ResourceCandidate
from .summary import BedrockInvestigationSummarizer
from .tools import ToolRegistry
from src.tools.kubernetes import (
    KubernetesOperationalTools,
    KubernetesSettings,
    discover_kubernetes_resources,
    get_kubernetes_api,
    verify_kubernetes_resource,
)


def build_bedrock_graph(
    *,
    registry: ToolRegistry,
    retriever: Retriever,
    settings: BedrockSettings | None = None,
    chat_model=None,
    max_iterations: int = 3,
    max_calls_per_iteration: int = 4,
):
    """Build the existing graph with one reusable Bedrock model client."""
    model = chat_model
    if model is None:
        resolved_settings = settings or BedrockSettings.from_environment()
        model = create_chat_model(resolved_settings)
    llm = BedrockLLM(model)
    planner = BedrockPlanner(llm, registry, max_calls=max_calls_per_iteration)
    analyst = BedrockAnalyst(llm)
    return build_graph(
        registry=registry,
        planner=planner,
        retriever=retriever,
        analyst=analyst,
        max_iterations=max_iterations,
        max_calls_per_iteration=max_calls_per_iteration,
    )


def build_bedrock_intake(
    *,
    llm: BedrockLLM,
    settings: KubernetesSettings,
    discoverer: Callable[[], Sequence[ResourceCandidate]] | None = None,
    verifier: Callable[[Resource], EvidenceResponse] | None = None,
) -> BedrockIncidentIntake:
    """Build the structured intake service using read-only Kubernetes discovery."""
    if discoverer is None:
        discoverer = partial(discover_kubernetes_resources, settings=settings)
    if verifier is None:
        verifier = partial(verify_kubernetes_resource, settings=settings)
    return BedrockIncidentIntake(
        llm,
        discoverer=discoverer,
        verifier=verifier,
        allowed_namespace=settings.allowed_namespace,
    )


def build_bedrock_assistant_graph(
    *,
    llm: BedrockLLM,
    intake: BedrockIncidentIntake,
    settings: KubernetesSettings,
    investigation_graph,
):
    """Build the central intent router with bounded operational read tools."""
    api = get_kubernetes_api(settings)
    return build_assistant_graph(
        classifier=IntentClassifier(llm),
        intake=intake,
        operational_tools=KubernetesOperationalTools(api, settings),
        investigation_graph=investigation_graph,
        summarizer=BedrockInvestigationSummarizer(llm),
    )


__all__ = [
    "build_bedrock_assistant_graph",
    "build_bedrock_graph",
    "build_bedrock_intake",
]
