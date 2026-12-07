"""Shared investigation state and structured output."""

from datetime import datetime, timedelta
from typing import Literal, NotRequired, TypedDict

from pydantic import BaseModel, ConfigDict, Field, JsonValue, field_validator


class Resource(BaseModel):
    kind: str
    namespace: str
    name: str


IncidentType = Literal[
    "CrashLoopBackOff",
    "ImagePullBackOff",
    "OOMKilled",
    "Pending Pod",
    "Deployment Failure",
    "Unknown / Other",
]
ResourceKind = Literal["Pod", "Deployment", "Unknown"]
Confidence = Literal["high", "medium", "low"]
AssistantIntent = Literal[
    "POD_STATUS",
    "DEPLOYMENT_STATUS",
    "NODE_STATUS",
    "CLUSTER_HEALTH",
    "RESOURCE_OVERVIEW",
    "INCIDENT_INVESTIGATION",
    "UNKNOWN",
]
OperationalResourceKind = Literal["Pod", "Deployment", "Node", "Cluster", "Unknown"]
PodPhase = Literal["Pending", "Running", "Succeeded", "Failed", "Unknown"]


class IntentFilters(BaseModel):
    model_config = ConfigDict(extra="forbid")

    node_name: str | None = None
    pod_phase: PodPhase | None = None
    not_running: bool | None = None
    minimum_restarts: int | None = Field(default=None, ge=0, le=10_000)


class IntentClassification(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: AssistantIntent
    resource_kind: OperationalResourceKind
    resource_name: str | None
    namespace: str | None
    requested_information: list[str]
    filters: IntentFilters
    confidence: Confidence
    rationale: str
    clarification_question: str | None


class IncidentClassification(BaseModel):
    incident_type: IncidentType
    incident_type_confidence: Confidence
    resource_kind: ResourceKind
    resource_name: str | None
    resource_confidence: Confidence
    rationale: str


class ResourceCandidate(BaseModel):
    candidate_id: str
    resource: Resource
    evidence: dict[str, JsonValue]


class ResourceSelection(BaseModel):
    selected_candidate_id: str | None
    candidate_ids: list[str]
    confidence: Confidence
    incident_type: IncidentType
    incident_type_confidence: Confidence
    rationale: str


class IncidentPreparation(BaseModel):
    incident_description: str
    classification: IncidentClassification
    candidates: list[ResourceCandidate]
    selected_resource: Resource | None
    suggested_candidate_ids: list[str]
    clarification_message: str | None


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


class OperationalReport(BaseModel):
    intent: AssistantIntent
    summary: dict[str, JsonValue]
    evidence: list[EvidenceResponse]
    collected_at: datetime

    @field_validator("collected_at")
    @classmethod
    def operational_timestamp_is_utc(cls, value: datetime) -> datetime:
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


class InvestigationSummary(BaseModel):
    evidence: list[Finding]
    knowledge: list[Finding]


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
    incident_classification: NotRequired[IncidentClassification]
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


class AssistantState(TypedDict):
    description: str
    intent_classification: NotRequired[IntentClassification]
    incident_preparation: NotRequired[IncidentPreparation]
    selected_resource: NotRequired[Resource]
    operational_report: NotRequired[OperationalReport]
    investigation_result: NotRequired[InvestigationResult]
    investigation_summary: NotRequired[InvestigationSummary]
    summary_error: NotRequired[str]
    clarification_question: NotRequired[str]


class AssistantResponse(BaseModel):
    description: str
    intent_classification: IntentClassification
    status: Literal["operational", "investigation", "clarification", "unknown"]
    operational_report: OperationalReport | None
    incident_preparation: IncidentPreparation | None
    investigation_result: InvestigationResult | None
    investigation_summary: InvestigationSummary | None = None
    summary_error: str | None = None
    clarification_question: str | None
