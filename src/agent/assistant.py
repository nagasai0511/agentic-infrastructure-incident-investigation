"""Single LangGraph router for operational visibility and incident investigation."""

from __future__ import annotations

from collections.abc import Callable
import logging
import time
from typing import Literal

from langgraph.graph import END, START, StateGraph

from src.tools.kubernetes.operations import KubernetesOperationalTools

from .bedrock import BedrockError, BedrockInvocationError
from .graph import investigate
from .intake import BedrockIncidentIntake
from .intent import IntentClassifier
from .operations import collect_operational_report
from .state import (
    AssistantResponse,
    AssistantState,
    IncidentPreparation,
    IntentClassification,
    InvestigationResult,
    InvestigationSummary,
    Resource,
)
from .tracing import trace_event

Investigator = Callable[..., InvestigationResult]
Summarizer = Callable[[InvestigationResult], InvestigationSummary]
LOGGER = logging.getLogger(__name__)


def build_assistant_graph(
    *,
    classifier: IntentClassifier,
    intake: BedrockIncidentIntake,
    operational_tools: KubernetesOperationalTools,
    investigation_graph,
    investigator: Investigator = investigate,
    summarizer: Summarizer | None = None,
):
    """Build one LangGraph routing operational and incident requests."""
    graph = StateGraph(AssistantState)

    def classify(state: AssistantState) -> dict:
        return {
            "intent_classification": classifier.classify(state["description"])
        }

    def operational(state: AssistantState) -> dict:
        classification = state["intent_classification"]
        return {
            "operational_report": collect_operational_report(
                classification,
                operational_tools,
            )
        }

    def prepare_incident(state: AssistantState) -> dict:
        return {
            "incident_preparation": intake.prepare(state["description"])
        }

    def run_investigation(state: AssistantState) -> dict:
        preparation = state["incident_preparation"]
        requested_resource = state.get("selected_resource")
        resource = requested_resource or preparation.selected_resource
        if resource is None:
            raise ValueError("An incident resource must be selected before investigation.")
        candidate_id = next(
            (
                item.candidate_id
                for item in preparation.candidates
                if item.resource == resource
            ),
            None,
        )
        verified_resource = intake.verify_selection(
            preparation,
            candidate_id=candidate_id,
            resource_kind=resource.kind if candidate_id is None else None,
            resource_name=resource.name if candidate_id is None else None,
        )
        result = investigator(
            investigation_graph,
            incident_description=preparation.incident_description,
            affected_resource=verified_resource,
            incident_classification=preparation.classification,
        )
        return {"investigation_result": result}

    def resume_clarification(_state: AssistantState) -> dict:
        return {}

    def summarize(state: AssistantState) -> dict:
        if summarizer is None:
            return {}
        try:
            return {"investigation_summary": summarizer(state["investigation_result"])}
        except (BedrockError, ValueError) as error:
            LOGGER.warning(
                "Investigation summary unavailable (type=%s)", type(error).__name__
            )
            trace_event(
                "investigation.summary_failed",
                level=40,
                failure_type=type(error).__name__,
            )
            return {"summary_error": "The investigation summary could not be generated."}

    graph.add_node("classify", classify)
    graph.add_node("operational", operational)
    graph.add_node("prepare_incident", prepare_incident)
    graph.add_node("investigate", run_investigation)
    graph.add_node("summarize", summarize)
    graph.add_node("resume_clarification", resume_clarification)
    graph.add_conditional_edges(
        START,
        lambda state: (
            "investigate"
            if state.get("selected_resource") is not None
            and state.get("incident_preparation") is not None
            else "resume_clarification"
            if state.get("incident_preparation") is not None
            else "classify"
        ),
        {
            "classify": "classify",
            "investigate": "investigate",
            "resume_clarification": "resume_clarification",
        },
    )

    def after_classification(
        state: AssistantState,
    ) -> Literal["operational", "prepare_incident", "__end__"]:
        intent = state["intent_classification"].intent
        if intent in {"POD_STATUS", "DEPLOYMENT_STATUS", "NODE_STATUS", "CLUSTER_HEALTH", "RESOURCE_OVERVIEW"}:
            return "operational"
        if intent == "INCIDENT_INVESTIGATION":
            return "prepare_incident"
        return END

    def after_preparation(
        state: AssistantState,
    ) -> Literal["investigate", "__end__"]:
        return (
            "investigate"
            if state["incident_preparation"].selected_resource is not None
            else END
        )

    graph.add_conditional_edges(
        "classify",
        after_classification,
        {
            "operational": "operational",
            "prepare_incident": "prepare_incident",
            END: END,
        },
    )
    graph.add_edge("operational", END)
    graph.add_conditional_edges(
        "prepare_incident",
        after_preparation,
        {"investigate": "investigate", END: END},
    )
    graph.add_edge("investigate", "summarize")
    graph.add_edge("summarize", END)
    graph.add_edge("resume_clarification", END)
    return graph.compile()


def run_assistant(
    graph,
    *,
    description: str,
    preparation: IncidentPreparation | None = None,
    selected_resource: Resource | None = None,
    intent_classification: IntentClassification | None = None,
) -> AssistantResponse:
    if not isinstance(description, str) or not description.strip():
        raise ValueError("Enter an infrastructure operations description.")
    initial: AssistantState = {"description": description.strip()}
    if preparation is not None:
        initial["incident_preparation"] = preparation
        initial["intent_classification"] = intent_classification or IntentClassification(
            intent="INCIDENT_INVESTIGATION",
            resource_kind=preparation.classification.resource_kind,
            resource_name=preparation.classification.resource_name,
            namespace="online-boutique",
            requested_information=[],
            filters={},
            confidence="high",
            rationale="Resuming the previously classified incident.",
            clarification_question=None,
        )
    if selected_resource is not None:
        initial["selected_resource"] = selected_resource
    for attempt in range(2):
        try:
            result = graph.invoke(initial, config={"recursion_limit": 50})
            break
        except BedrockInvocationError as exc:
            if not exc.retryable or attempt == 1:
                if exc.retryable:
                    trace_event(
                        "assistant.retry_exhausted",
                        level=40,
                        attempts=attempt + 1,
                        failure_type=type(exc).__name__,
                    )
                raise
            trace_event(
                "assistant.retry_scheduled",
                failure_type=type(exc).__name__,
                retry_number=attempt + 1,
                delay_seconds=5,
            )
            time.sleep(5)
    classification = result.get("intent_classification")
    if classification is None:
        raise ValueError("The assistant workflow did not classify the request.")
    operational_report = result.get("operational_report")
    preparation_result = result.get("incident_preparation")
    investigation_result = result.get("investigation_result")
    status: Literal["operational", "investigation", "clarification", "unknown"]
    if operational_report is not None:
        status = "operational"
    elif investigation_result is not None:
        status = "investigation"
    elif preparation_result is not None:
        status = "clarification"
    else:
        status = "unknown"
    return AssistantResponse(
        description=description.strip(),
        intent_classification=classification,
        status=status,
        operational_report=operational_report,
        incident_preparation=preparation_result,
        investigation_result=investigation_result,
        investigation_summary=result.get("investigation_summary"),
        summary_error=result.get("summary_error"),
        clarification_question=(
            classification.clarification_question if status == "unknown" else None
        ),
    )
