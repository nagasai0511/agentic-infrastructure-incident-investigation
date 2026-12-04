"""Shared investigation state and structured output."""

from datetime import datetime, timedelta
from typing import Literal, TypedDict

from pydantic import BaseModel, JsonValue, field_validator


class Resource(BaseModel):
    kind: str
    namespace: str
    name: str


class EvidenceError(BaseModel):
    code: str
    message: str


class EvidenceResponse(BaseModel):
    tool_name: str
    status: Literal["success", "error", "insufficient"]
    resource: Resource
    evidence: dict[str, JsonValue]
    source: str
    collected_at: datetime
    error: EvidenceError | None

    @field_validator("collected_at")
    @classmethod
    def timestamp_is_utc(cls, value: datetime) -> datetime:
        if value.utcoffset() != timedelta(0):
            raise ValueError("collected_at must be a timezone-aware UTC timestamp")
        return value


class EvidenceReference(BaseModel):
    evidence_index: int
    json_pointer: str | None


class KnowledgeDocument(BaseModel):
    title: str
    section: str | None
    source: str
    metadata: dict[str, JsonValue]
    content: str


class Finding(BaseModel):
    statement: str
    evidence_refs: list[EvidenceReference]
    knowledge_refs: list[int]


class Contradiction(BaseModel):
    description: str
    evidence_refs: list[EvidenceReference]


class Recommendation(BaseModel):
    action: str
    evidence_refs: list[EvidenceReference]
    knowledge_refs: list[int]


class ToolCall(BaseModel):
    tool_name: Literal[
        "get_pod_details",
        "get_container_logs",
        "get_pod_events",
        "get_deployment_details",
    ]
    arguments: dict[str, JsonValue]


class Assessment(BaseModel):
    confirmed_facts: list[Finding]
    probable_causes: list[Finding]
    assumptions: list[Finding]
    missing_information: list[str]
    contradictions: list[Contradiction]
    recommendations: list[Recommendation]
    confidence: Literal["high", "medium", "low", "insufficient"]


class ExecutionDetails(BaseModel):
    started_at: datetime
    completed_at: datetime
    iterations: int
    tool_calls: list[ToolCall]
    errors: list[str]


class InvestigationResult(BaseModel):
    incident_summary: str
    affected_resource: Resource | None
    evidence: list[EvidenceResponse]
    knowledge_sources: list[KnowledgeDocument]
    assessment: Assessment
    human_review_required: bool
    execution: ExecutionDetails


class InvestigationState(TypedDict):
    incident_description: str
    affected_resource: Resource | None
    evidence: list[EvidenceResponse]
    knowledge_sources: list[KnowledgeDocument]
    retrieval_error: str | None
    pending_tool_calls: list[ToolCall]
    assessment: Assessment | None
    iterations: int
    started_at: datetime
    tool_calls: list[ToolCall]
    errors: list[str]
    result: InvestigationResult | None
