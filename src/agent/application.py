"""Factory for a Bedrock-backed LangGraph investigation workflow."""

from .analyst import BedrockAnalyst
from .bedrock import BedrockLLM, BedrockSettings, create_chat_model
from .graph import build_graph
from .nodes import Retriever
from .planner import BedrockPlanner
from .tools import ToolRegistry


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


__all__ = ["build_bedrock_graph"]
