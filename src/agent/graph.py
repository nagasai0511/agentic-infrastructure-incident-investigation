"""Central LangGraph investigation workflow."""

from datetime import datetime, timezone
from typing import Literal

from langgraph.graph import END, START, StateGraph

from . import nodes
from .state import (
    IncidentClassification,
    InvestigationResult,
    InvestigationState,
    Resource,
)
from .tools import ToolRegistry


def build_graph(
    *,
    registry: ToolRegistry,
    planner: nodes.Planner,
    retriever: nodes.Retriever,
    analyst: nodes.Analyst,
    max_iterations: int,
    max_calls_per_iteration: int,
):
    if (
        type(max_iterations) is not int
        or type(max_calls_per_iteration) is not int
        or not 1 <= max_iterations <= 20
        or not 1 <= max_calls_per_iteration <= 20
    ):
        raise ValueError("Iteration and call limits must be between 1 and 20")
    graph = StateGraph(InvestigationState)
    graph.add_node(
        "plan", lambda state: nodes.plan(state, planner, max_calls_per_iteration)
    )
    graph.add_node("collect", lambda state: nodes.collect(state, registry))
    graph.add_node("retrieve", lambda state: nodes.retrieve(state, retriever))
    graph.add_node("analyze", lambda state: nodes.analyze(state, analyst))
    graph.add_node("finalize", nodes.finalize)

    def after_plan(state: InvestigationState) -> Literal["collect", "finalize"]:
        if not state["pending_tool_calls"] and state["assessment"] is not None:
            return "finalize"
        return "collect"

    def after_analysis(state: InvestigationState) -> Literal["plan", "finalize"]:
        assessment = state["assessment"]
        if assessment is None:
            raise ValueError("Analysis did not produce an assessment")
        if (
            (assessment.missing_information or assessment.contradictions)
            and state["iterations"] < max_iterations
        ):
            return "plan"
        return "finalize"

    graph.add_edge(START, "plan")
    graph.add_conditional_edges("plan", after_plan)
    graph.add_edge("collect", "retrieve")
    graph.add_edge("retrieve", "analyze")
    graph.add_conditional_edges("analyze", after_analysis)
    graph.add_edge("finalize", END)
    return graph.compile()


def investigate(
    graph,
    *,
    incident_description: str,
    affected_resource: Resource | None = None,
    incident_classification: IncidentClassification | None = None,
) -> InvestigationResult:
    if not incident_description.strip():
        raise ValueError("Incident description must not be empty")
    initial: InvestigationState = {
        "incident_description": incident_description,
        "affected_resource": affected_resource,
        "evidence": [],
        "knowledge_sources": [],
        "retrieval_error": None,
        "pending_tool_calls": [],
        "assessment": None,
        "iterations": 0,
        "started_at": datetime.now(timezone.utc),
        "tool_calls": [],
        "errors": [],
        "result": None,
    }
    if incident_classification is not None:
        initial["incident_classification"] = incident_classification
    state = graph.invoke(initial, config={"recursion_limit": 200})
    result = state["result"]
    if result is None:
        raise ValueError("Investigation did not produce a result")
    return InvestigationResult.model_validate(result)
