"""Graph nodes and evidence-reference validation."""

import json
import re
from collections.abc import Callable, Sequence
from datetime import datetime, timezone

from .state import (
    Assessment,
    EvidenceReference,
    EvidenceResponse,
    ExecutionDetails,
    InvestigationResult,
    InvestigationState,
    KnowledgeDocument,
    ToolCall,
)
from .tools import ToolRegistry
from .tracing import trace_event

Planner = Callable[[InvestigationState], Sequence[ToolCall]]
Retriever = Callable[[InvestigationState], Sequence[KnowledgeDocument]]
Analyst = Callable[[InvestigationState], Assessment]


class KnowledgeRetrievalError(Exception):
    """Expected failure reported by an injected knowledge retriever."""


def plan(
    state: InvestigationState, planner: Planner, max_calls: int
) -> dict:
    iteration = state["iterations"] + 1
    trace_event("investigation.planning_started", iteration=iteration)
    try:
        calls = [ToolCall.model_validate(call) for call in planner(state)]
    except Exception as exc:
        trace_event(
            "investigation.planning_failed",
            level=40,
            iteration=iteration,
            failure_type=type(exc).__name__,
            failure_detail=str(exc)[:300],
        )
        raise
    if len(calls) > max_calls:
        raise ValueError("Planner exceeded the per-iteration tool call limit")
    trace_event(
        "investigation.planning_completed",
        iteration=iteration,
        tool_names=[call.tool_name for call in calls],
        call_count=len(calls),
    )
    return {"pending_tool_calls": calls, "iterations": state["iterations"] + 1}


def collect(state: InvestigationState, registry: ToolRegistry) -> dict:
    evidence = list(state["evidence"])
    calls = list(state["tool_calls"])
    errors = list(state["errors"])
    for call in state["pending_tool_calls"]:
        response = registry.invoke(call)
        calls.append(call)
        evidence.append(response)
        if response.status == "error":
            assert response.error is not None
            errors.append(f"{call.tool_name}: {response.error.code}")
    return {"evidence": evidence, "tool_calls": calls, "errors": errors}


def retrieve(state: InvestigationState, retriever: Retriever) -> dict:
    trace_event(
        "knowledge_retrieval.started",
        evidence_count=len(state["evidence"]),
        incident_type=(
            state.get("incident_classification").incident_type
            if state.get("incident_classification")
            else None
        ),
    )
    try:
        documents = retriever(state)
    except (KnowledgeRetrievalError, TimeoutError, ConnectionError) as exc:
        trace_event(
            "knowledge_retrieval.failed",
            level=40,
            failure_type=type(exc).__name__,
        )
        error = "Knowledge retrieval failed."
        return {
            "retrieval_error": error,
            "errors": [*state["errors"], error],
        }
    except Exception as exc:
        trace_event(
            "knowledge_retrieval.failed",
            level=40,
            failure_type=type(exc).__name__,
        )
        raise
    sources = [KnowledgeDocument.model_validate(item) for item in documents]
    trace_event(
        "knowledge_retrieval.completed",
        source_count=len(sources),
        source_titles=[source.title[:120] for source in sources[:10]],
    )
    return {
        "knowledge_sources": sources,
        "retrieval_error": None,
    }


def _validate_reference(ref: EvidenceReference, evidence: list[EvidenceResponse]) -> None:
    if not 0 <= ref.evidence_index < len(evidence):
        raise ValueError("Evidence reference is out of range")
    pointer = ref.json_pointer
    if pointer is None or pointer == "":
        return
    if not pointer.startswith("/"):
        raise ValueError("Invalid JSON pointer")
    value = evidence[ref.evidence_index].evidence
    for part in pointer[1:].split("/"):
        if re.search(r"~(?![01])", part):
            raise ValueError("Invalid JSON pointer escape")
        key = part.replace("~1", "/").replace("~0", "~")
        if isinstance(value, dict) and key in value:
            value = value[key]
        elif isinstance(value, list) and re.fullmatch(r"0|[1-9][0-9]*", key):
            index = int(key)
            if index >= len(value):
                raise ValueError("JSON pointer is out of range")
            value = value[index]
        else:
            raise ValueError("JSON pointer does not identify evidence")


def _validate_assessment(
    assessment: Assessment,
    evidence: list[EvidenceResponse],
    knowledge: list[KnowledgeDocument],
) -> None:
    for finding in assessment.confirmed_facts + assessment.probable_causes:
        if not finding.evidence_refs:
            raise ValueError("Confirmed facts and probable causes require evidence")
        if any(
            not 0 <= ref.evidence_index < len(evidence)
            or evidence[ref.evidence_index].status != "success"
            for ref in finding.evidence_refs
        ):
            raise ValueError("Findings require successful evidence")
    for item in (
        assessment.confirmed_facts
        + assessment.probable_causes
        + assessment.assumptions
        + assessment.recommendations
    ):
        for ref in item.evidence_refs:
            _validate_reference(ref, evidence)
        if any(not 0 <= index < len(knowledge) for index in item.knowledge_refs):
            raise ValueError("Knowledge reference is out of range")
    for recommendation in assessment.recommendations:
        if not recommendation.evidence_refs and not recommendation.knowledge_refs:
            raise ValueError("Recommendations require supporting references")
    for contradiction in assessment.contradictions:
        references = {
            (ref.evidence_index, ref.json_pointer)
            for ref in contradiction.evidence_refs
        }
        if len(references) < 2:
            raise ValueError("Contradictions require at least two evidence references")
        for ref in contradiction.evidence_refs:
            _validate_reference(ref, evidence)


def analyze(state: InvestigationState, analyst: Analyst) -> dict:
    trace_event(
        "investigation.assessment_started",
        iteration=state["iterations"],
        evidence_count=len(state["evidence"]),
        knowledge_count=len(state["knowledge_sources"]),
    )
    try:
        assessment = Assessment.model_validate(analyst(state))
        _validate_assessment(assessment, state["evidence"], state["knowledge_sources"])
    except Exception as exc:
        trace_event(
            "investigation.assessment_failed",
            level=40,
            iteration=state["iterations"],
            failure_type=type(exc).__name__,
            failure_detail=str(exc)[:300],
        )
        raise

    latest = {}
    for call, response in zip(state["tool_calls"], state["evidence"], strict=True):
        key = (call.tool_name, json.dumps(call.arguments, sort_keys=True))
        latest[key] = response
    missing = list(assessment.missing_information)
    if not state["evidence"]:
        missing.append("No live evidence was collected.")
    if not assessment.probable_causes:
        missing.append("No supported probable cause identified.")
    if state["retrieval_error"] is not None:
        missing.append(state["retrieval_error"])
    for response in latest.values():
        if response.status != "success":
            missing.append(
                f"{response.tool_name} returned {response.status} for "
                f"{response.resource.kind} {response.resource.name}."
            )
    missing = list(dict.fromkeys(missing))
    model_confidence = assessment.confidence
    confidence = model_confidence
    confidence_adjustment = "none"
    failed_evidence = any(
        response.status == "error" for response in latest.values()
    )
    if (
        not assessment.probable_causes
        or not any(item.status == "success" for item in state["evidence"])
    ):
        confidence = "insufficient"
        confidence_adjustment = "no_supported_cause_or_live_evidence"
    elif (
        assessment.contradictions
        or failed_evidence
        or state["retrieval_error"] is not None
    ) and confidence in {"high", "medium"}:
        confidence = "low"
        confidence_adjustment = (
            "contradictions"
            if assessment.contradictions
            else "failed_evidence"
            if failed_evidence
            else "retrieval_failure"
        )
    elif missing and confidence == "high":
        confidence = "medium"
        confidence_adjustment = "missing_information"
    trace_event(
        "investigation.assessment_completed",
        iteration=state["iterations"],
        confirmed_fact_count=len(assessment.confirmed_facts),
        probable_cause_count=len(assessment.probable_causes),
        recommendation_count=len(assessment.recommendations),
        missing_information_count=len(missing),
        contradiction_count=len(assessment.contradictions),
        model_confidence=model_confidence,
        confidence=confidence,
        confidence_adjustment=confidence_adjustment,
    )
    return {
        "assessment": assessment.model_copy(
            update={"missing_information": missing, "confidence": confidence}
        )
    }


def finalize(state: InvestigationState) -> dict:
    assessment = state["assessment"]
    if assessment is None:
        raise ValueError("Cannot finalize without an assessment")
    trace_event(
        "investigation.completed",
        iteration_count=state["iterations"],
        tool_call_count=len(state["tool_calls"]),
        evidence_count=len(state["evidence"]),
        knowledge_count=len(state["knowledge_sources"]),
        confidence=assessment.confidence,
    )
    return {
        "result": InvestigationResult(
            incident_summary=state["incident_description"],
            affected_resource=state["affected_resource"],
            evidence=state["evidence"],
            knowledge_sources=state["knowledge_sources"],
            assessment=assessment,
            human_review_required=True,
            execution=ExecutionDetails(
                started_at=state["started_at"],
                completed_at=datetime.now(timezone.utc),
                iterations=state["iterations"],
                tool_calls=state["tool_calls"],
                errors=state["errors"],
            ),
        )
    }
