from datetime import datetime, timezone
from unittest.mock import Mock

import pytest

from src.agent.assistant import build_assistant_graph, run_assistant
from src.agent.bedrock import InvalidBedrockResponseError
from src.agent.intake import (
    BedrockIncidentIntake,
    ClassificationResponse,
    ResourceSelectionError,
)
from src.agent.state import (
    Assessment,
    EvidenceResponse,
    ExecutionDetails,
    IncidentClassification,
    IncidentPreparation,
    IntentClassification,
    InvestigationResult,
    InvestigationSummary,
    Resource,
)

NOW = datetime.now(timezone.utc)
NAMESPACE = "online-boutique"


def intent(value):
    return IntentClassification(
        intent=value,
        resource_kind="Cluster" if value == "CLUSTER_HEALTH" else "Pod",
        resource_name=None,
        namespace=NAMESPACE,
        requested_information=["status"],
        filters={},
        confidence="high",
        rationale="The requested workflow is clear.",
        clarification_question=None,
    )


def preparation(description):
    return IncidentPreparation(
        incident_description=description,
        classification=IncidentClassification(
            incident_type="CrashLoopBackOff",
            incident_type_confidence="high",
            resource_kind="Pod",
            resource_name=None,
            resource_confidence="medium",
            rationale="The description describes repeated restarts.",
        ),
        candidates=[],
        selected_resource=None,
        suggested_candidate_ids=[],
        clarification_message="Select the affected pod.",
    )


def result(resource):
    return InvestigationResult(
        incident_summary="Pod restart investigation",
        affected_resource=resource,
        evidence=[],
        knowledge_sources=[],
        assessment=Assessment(
            confirmed_facts=[],
            probable_causes=[],
            assumptions=[],
            missing_information=["No evidence supplied in this test."],
            contradictions=[],
            recommendations=[],
            confidence="insufficient",
        ),
        human_review_required=True,
        execution=ExecutionDetails(
            started_at=NOW,
            completed_at=NOW,
            iterations=0,
            tool_calls=[],
            errors=[],
        ),
    )


def inventory_response(tool_name, kind):
    return EvidenceResponse(
        tool_name=tool_name,
        status="success",
        resource=Resource(
            kind=kind,
            namespace="cluster" if kind == "NodeList" else NAMESPACE,
            name="all",
        ),
        evidence={"items": [], "returned": 0, "truncated": False},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )


class StubClassifier:
    def __init__(self, value):
        self.value = value
        self.calls = []

    def classify(self, description):
        self.calls.append(description)
        return self.value


class StubIntake:
    def __init__(self):
        self.prepare_calls = []
        self.verify_calls = []
        self.prepared = None

    def prepare(self, description):
        self.prepare_calls.append(description)
        self.prepared = preparation(description)
        return self.prepared

    def verify_selection(self, prepared, *, candidate_id, resource_kind, resource_name):
        self.verify_calls.append((prepared.incident_description, resource_kind, resource_name))
        return Resource(
            kind=resource_kind or "Pod",
            namespace=NAMESPACE,
            name=resource_name or "frontend-123",
        )


class StubOperationalTools:
    def __init__(self):
        self.calls = []

    def list_pods(self, **kwargs):
        self.calls.append("pods")
        return inventory_response("list_pods", "PodList")

    def list_deployments(self, **kwargs):
        self.calls.append("deployments")
        return inventory_response("list_deployments", "DeploymentList")

    def list_nodes(self):
        self.calls.append("nodes")
        return inventory_response("list_nodes", "NodeList")

    def list_warning_events(self, **kwargs):
        self.calls.append("events")
        return inventory_response("list_warning_events", "WarningEventList")


def build_workflow(intent_value, *, selected_result=None, summarizer=None):
    classifier = StubClassifier(intent_value)
    intake = StubIntake()
    tools = StubOperationalTools()
    investigations = []

    def investigator(_graph, **kwargs):
        investigations.append(kwargs)
        return result(kwargs["affected_resource"])

    workflow = build_assistant_graph(
        classifier=classifier,
        intake=intake,
        operational_tools=tools,
        investigation_graph=object(),
        investigator=investigator,
        summarizer=summarizer,
    )
    return workflow, classifier, intake, tools, investigations


def test_summary_failure_preserves_completed_investigation():
    def fail_summary(_result):
        raise InvalidBedrockResponseError("invalid summary")

    workflow, _, _, _, _ = build_workflow(
        intent("INCIDENT_INVESTIGATION"), summarizer=fail_summary
    )
    description = "The frontend pod is repeatedly restarting."
    first = run_assistant(workflow, description=description)
    resumed = run_assistant(
        workflow,
        description=description,
        preparation=first.incident_preparation,
        selected_resource=Resource(kind="Pod", namespace=NAMESPACE, name="frontend-123"),
    )

    assert resumed.status == "investigation"
    assert resumed.investigation_result is not None
    assert resumed.investigation_summary is None
    assert resumed.summary_error == "The investigation summary could not be generated."


def test_completed_investigation_includes_generated_summary():
    summary = InvestigationSummary(evidence=[], knowledge=[])
    calls = []

    def summarize(investigation):
        calls.append(investigation)
        return summary

    workflow, _, _, _, _ = build_workflow(
        intent("INCIDENT_INVESTIGATION"), summarizer=summarize
    )
    description = "The frontend pod is repeatedly restarting."
    first = run_assistant(workflow, description=description)
    resumed = run_assistant(
        workflow,
        description=description,
        preparation=first.incident_preparation,
        selected_resource=Resource(kind="Pod", namespace=NAMESPACE, name="frontend-123"),
    )

    assert len(calls) == 1
    assert resumed.investigation_summary == summary
    assert resumed.summary_error is None


def test_operational_request_does_not_invoke_investigation_summarizer():
    calls = []

    def summarize(investigation):
        calls.append(investigation)
        return InvestigationSummary(evidence=[], knowledge=[])

    workflow, _, _, _, _ = build_workflow(intent("POD_STATUS"), summarizer=summarize)
    response = run_assistant(workflow, description="Show pod status.")

    assert response.status == "operational"
    assert calls == []


def test_pod_status_routes_to_live_operational_report_without_incident_work():
    workflow, classifier, intake, tools, investigations = build_workflow(intent("POD_STATUS"))

    response = run_assistant(
        workflow,
        description="Review status for all the pods in our nodes.",
    )

    assert response.status == "operational"
    assert response.intent_classification.intent == "POD_STATUS"
    assert tools.calls == ["pods"]
    assert classifier.calls == ["Review status for all the pods in our nodes."]
    assert intake.prepare_calls == []
    assert investigations == []


def test_deployment_and_cluster_intents_collect_their_relevant_sources():
    deployment_graph, _, _, deployment_tools, _ = build_workflow(
        intent("DEPLOYMENT_STATUS")
    )
    deployment_response = run_assistant(
        deployment_graph,
        description="Show deployment statuses.",
    )
    assert deployment_response.status == "operational"
    assert deployment_tools.calls == ["deployments"]

    health_graph, _, _, health_tools, _ = build_workflow(intent("CLUSTER_HEALTH"))
    health_response = run_assistant(
        health_graph,
        description="Check overall cluster health.",
    )
    assert health_response.status == "operational"
    assert health_tools.calls == ["pods", "deployments", "nodes", "events"]


def test_incident_routes_to_intake_and_preserves_original_description_on_resume():
    description = "The frontend pod is repeatedly restarting."
    workflow, classifier, intake, tools, investigations = build_workflow(
        intent("INCIDENT_INVESTIGATION")
    )

    first = run_assistant(workflow, description=description)

    assert first.status == "clarification"
    assert intake.prepare_calls == [description]
    assert tools.calls == []
    assert investigations == []

    selected = Resource(kind="Pod", namespace=NAMESPACE, name="frontend-123")
    resumed = run_assistant(
        workflow,
        description=description,
        preparation=first.incident_preparation,
        selected_resource=selected,
        intent_classification=first.intent_classification,
    )

    assert resumed.status == "investigation"
    assert classifier.calls == [description]
    assert intake.prepare_calls == [description]
    assert investigations[0]["incident_description"] == description
    assert investigations[0]["affected_resource"] == selected


@pytest.mark.parametrize(
    ("kind", "verification_status"),
    [("Pod", "success"), ("Deployment", "success"), ("Pod", "error")],
)
def test_explicit_resource_is_verified_before_automatic_investigation(
    kind, verification_status
):
    description = f"Investigate {kind} frontend-123 behaving unexpectedly."
    resource = Resource(kind=kind, namespace=NAMESPACE, name="frontend-123")
    llm = Mock()
    llm.invoke_json.return_value = ClassificationResponse(
        incident_type="Unknown / Other",
        incident_type_confidence="low",
        resource_kind=kind,
        resource_name=resource.name,
        resource_confidence="high",
        rationale="An exact resource is named, but the cause is unknown.",
    )
    events = []

    def verify(selected):
        events.append(("verify", selected))
        return EvidenceResponse(
            tool_name=(
                "get_pod_details" if kind == "Pod" else "get_deployment_details"
            ),
            status=verification_status,
            resource=selected,
            evidence={},
            source="kubernetes_api",
            collected_at=NOW,
            error=(
                {"code": "API_TIMEOUT", "message": "Kubernetes request timed out."}
                if verification_status == "error"
                else None
            ),
        )

    intake = BedrockIncidentIntake(
        llm,
        discoverer=lambda: [],
        verifier=verify,
        allowed_namespace=NAMESPACE,
    )

    def investigator(_graph, **kwargs):
        events.append(("investigate", kwargs["affected_resource"]))
        assert kwargs["incident_description"] == description
        assert kwargs["incident_classification"].incident_type == "Unknown / Other"
        return result(kwargs["affected_resource"])

    workflow = build_assistant_graph(
        classifier=StubClassifier(intent("INCIDENT_INVESTIGATION")),
        intake=intake,
        operational_tools=StubOperationalTools(),
        investigation_graph=object(),
        investigator=investigator,
    )

    if verification_status == "error":
        with pytest.raises(ResourceSelectionError, match="API_TIMEOUT"):
            run_assistant(workflow, description=description)
        assert events == [("verify", resource)]
    else:
        response = run_assistant(workflow, description=description)
        assert response.status == "investigation"
        assert response.investigation_result.affected_resource == resource
        assert events == [
            ("verify", resource),
            ("verify", resource),
            ("investigate", resource),
        ]


def test_unknown_intent_returns_clarification_without_live_tool_calls():
    unknown = intent("UNKNOWN").model_copy(
        update={
            "clarification_question": "Do you want a status report or incident analysis?"
        }
    )
    workflow, _, intake, tools, investigations = build_workflow(unknown)

    response = run_assistant(
        workflow,
        description="Can you look into it?",
    )

    assert response.status == "unknown"
    assert response.clarification_question == unknown.clarification_question
    assert intake.prepare_calls == []
    assert tools.calls == []
    assert investigations == []
