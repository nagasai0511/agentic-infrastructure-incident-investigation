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

Planner = Callable[[InvestigationState], Sequence[ToolCall]]
Retriever = Callable[[InvestigationState], Sequence[KnowledgeDocument]]
Analyst = Callable[[InvestigationState], Assessment]


class KnowledgeRetrievalError(Exception):
    """Expected failure reported by an injected knowledge retriever."""


def plan(
    state: InvestigationState, planner: Planner, max_calls: int
) -> dict:
    calls = [ToolCall.model_validate(call) for call in planner(state)]
    if len(calls) > max_calls:
        raise ValueError("Planner exceeded the per-iteration tool call limit")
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
    try:
        documents = retriever(state)
    except (KnowledgeRetrievalError, TimeoutError, ConnectionError):
        error = "Knowledge retrieval failed."
        return {
            "retrieval_error": error,
            "errors": [*state["errors"], error],
        }
    return {
        "knowledge_sources": [KnowledgeDocument.model_validate(item) for item in documents],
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
    assessment = Assessment.model_validate(analyst(state))
    _validate_assessment(assessment, state["evidence"], state["knowledge_sources"])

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
    confidence = assessment.confidence
    if (
        not assessment.probable_causes
        or not any(item.status == "success" for item in state["evidence"])
    ):
        confidence = "insufficient"
    elif (missing or assessment.contradictions) and confidence in {"high", "medium"}:
        confidence = "low"
    return {
        "assessment": assessment.model_copy(
            update={"missing_information": missing, "confidence": confidence}
        )
    }


def finalize(state: InvestigationState) -> dict:
    assessment = state["assessment"]
    if assessment is None:
        raise ValueError("Cannot finalize without an assessment")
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
