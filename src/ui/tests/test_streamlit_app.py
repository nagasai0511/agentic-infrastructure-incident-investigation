from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from src.agent.assistant import build_assistant_graph
from src.agent.graph import build_graph
from src.agent.state import (
    Assessment,
    EvidenceResponse,
    ExecutionDetails,
    Finding,
    IncidentClassification,
    IncidentPreparation,
    IntentClassification,
    InvestigationResult,
    KnowledgeDocument,
    Recommendation,
    Resource,
    ResourceCandidate,
    ToolCall,
)
from src.agent.tools import ToolRegistry
from src.ui.streamlit_app import InvestigationRuntime, run_investigation
from src.tools.kubernetes.client import APPROVED_NAMESPACE
from src.agent.intake import ResourceSelectionError

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"
NOW = datetime.now(timezone.utc)


def app_main_for_test(runtime):
    from src.ui.streamlit_app import main

    main(runtime_factory=lambda: runtime)


def main_app_for_runtime(runtime):
    return AppTest.from_function(app_main_for_test, args=(runtime,))


def build_mock_graph(planned_calls):
    def get_pod_details(*, namespace, pod_name):
        return EvidenceResponse(
            tool_name="get_pod_details",
            status="success",
            resource=Resource(kind="Pod", namespace=namespace, name=pod_name),
            evidence={"phase": "Running", "waiting_reason": "CrashLoopBackOff"},
            source="mock",
            collected_at=NOW,
            error=None,
        )

    registry = ToolRegistry(
        {"get_pod_details": get_pod_details},
        approved_namespace=APPROVED_NAMESPACE,
        max_log_lines=100,
    )

    def planner(state):
        planned_calls.append(
            (state["incident_description"], state.get("incident_classification"))
        )
        if state["iterations"] == 0:
            return [
                ToolCall(
                    tool_name="get_pod_details",
                    arguments={
                        "namespace": APPROVED_NAMESPACE,
                        "pod_name": (
                            state["affected_resource"].name
                            if state["affected_resource"]
                            else "checkout"
                        ),
                    },
                )
            ]
        return []

    def analyst(state):
        return Assessment(
            confirmed_facts=[
                Finding(
                    statement="The reported waiting reason is CrashLoopBackOff.",
                    evidence_refs=[{"evidence_index": 0, "json_pointer": "/waiting_reason"}],
                    knowledge_refs=[],
                )
            ],
            probable_causes=[],
            assumptions=[],
            missing_information=["Further diagnosis is needed."],
            contradictions=[],
            recommendations=[
                Recommendation(
                    action="Review the container logs.",
                    evidence_refs=[{"evidence_index": 0, "json_pointer": "/phase"}],
                    knowledge_refs=[],
                )
            ],
            confidence="insufficient",
        )

    return build_graph(
        registry=registry,
        planner=planner,
        retriever=lambda _state: [],
        analyst=analyst,
        max_iterations=2,
        max_calls_per_iteration=2,
    )


def make_preparation(*, candidates=None, selected_resource=None, description=None):
    candidates = candidates or []
    return IncidentPreparation(
        incident_description=description or "The frontend pod is restarting.",
        classification=IncidentClassification(
            incident_type="CrashLoopBackOff",
            incident_type_confidence="high",
            resource_kind="Pod",
            resource_name=None,
            resource_confidence="low",
            rationale="The description reports repeated restarts.",
        ),
        candidates=candidates,
        selected_resource=selected_resource,
        suggested_candidate_ids=[item.candidate_id for item in candidates],
        clarification_message="Select the affected resource.",
    )


class StubIntake:
    def __init__(self, preparation):
        self.preparation = preparation
        self.verified = []
        self.prepare_calls = 0

    def prepare(self, description):
        self.prepare_calls += 1
        self.preparation = self.preparation.model_copy(
            update={"incident_description": description}
        )
        return self.preparation

    def verify_selection(
        self,
        preparation,
        *,
        candidate_id=None,
        resource_kind=None,
        resource_name=None,
    ):
        if candidate_id:
            candidate = next(
                (
                    item
                    for item in preparation.candidates
                    if item.candidate_id == candidate_id
                ),
                None,
            )
            if candidate is None:
                raise ResourceSelectionError("Select a resource from the discovered candidate list.")
            resource = candidate.resource
        else:
            if resource_kind not in {"Pod", "Deployment"} or not resource_name:
                raise ResourceSelectionError("Enter a valid Kubernetes resource name.")
            resource = Resource(
                kind=resource_kind,
                namespace=APPROVED_NAMESPACE,
                name=resource_name,
            )
        self.verified.append(resource)
        return resource


class StubIntentClassifier:
    def __init__(self, classification):
        self.classification = classification

    def classify(self, _description):
        return self.classification


class StubOperationalTools:
    def __init__(self):
        self.calls = []

    def _response(self, name, kind):
        return EvidenceResponse(
            tool_name=name,
            status="success",
            resource=Resource(
                kind=kind,
                namespace="cluster" if kind == "NodeList" else APPROVED_NAMESPACE,
                name="all",
            ),
            evidence={"items": [], "returned": 0, "truncated": False},
            source="mock",
            collected_at=NOW,
            error=None,
        )

    def list_pods(self, **_filters):
        self.calls.append("pods")
        return self._response("list_pods", "PodList")

    def list_deployments(self, **_filters):
        self.calls.append("deployments")
        return self._response("list_deployments", "DeploymentList")

    def list_nodes(self):
        self.calls.append("nodes")
        return self._response("list_nodes", "NodeList")

    def list_warning_events(self, **_filters):
        self.calls.append("events")
        return self._response("list_warning_events", "WarningEventList")


def make_runtime(*, preparation=None, planned_calls=None, intent="INCIDENT_INVESTIGATION"):
    planned_calls = planned_calls if planned_calls is not None else []
    graph = build_mock_graph(planned_calls)
    intake = StubIntake(preparation or make_preparation())
    intent_classification = IntentClassification(
        intent=intent,
        resource_kind="Pod" if intent == "INCIDENT_INVESTIGATION" else "Cluster",
        resource_name=None,
        namespace=APPROVED_NAMESPACE,
        requested_information=["status"],
        filters={},
        confidence="high",
        rationale="Stub classification.",
        clarification_question=None,
    )
    operational_tools = StubOperationalTools()
    assistant_graph = build_assistant_graph(
        classifier=StubIntentClassifier(intent_classification),
        intake=intake,
        operational_tools=operational_tools,
        investigation_graph=graph,
    )
    return (
        InvestigationRuntime(
            graph=graph,
            intake=intake,
            allowed_namespace=APPROVED_NAMESPACE,
            assistant_graph=assistant_graph,
        ),
        planned_calls,
    )


def make_result(*, evidence=None, knowledge=None):
    return InvestigationResult(
        incident_summary="Checkout pod is restarting.",
        affected_resource=Resource(
            kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"
        ),
        evidence=evidence or [],
        knowledge_sources=knowledge or [],
        assessment=Assessment(
            confirmed_facts=[
                Finding(
                    statement="The pod is in CrashLoopBackOff.",
                    evidence_refs=[{"evidence_index": 0, "json_pointer": "/phase"}]
                    if evidence
                    else [],
                    knowledge_refs=[],
                )
            ]
            if evidence
            else [],
            probable_causes=[],
            assumptions=[],
            missing_information=[],
            contradictions=[],
            recommendations=[
                Recommendation(
                    action="Review the pod status.",
                    evidence_refs=[{"evidence_index": 0, "json_pointer": "/phase"}]
                    if evidence
                    else [],
                    knowledge_refs=[],
                )
            ]
            if evidence
            else [],
            confidence="insufficient",
        ),
        human_review_required=True,
        execution=ExecutionDetails(
            started_at=NOW,
            completed_at=NOW,
            iterations=1,
            tool_calls=[],
            errors=[],
        ),
    )


def test_streamlit_application_loads():
    app = AppTest.from_file(str(APP_PATH)).run()

    assert not app.exception
    assert app.title[0].value == "Agentic Infrastructure Incident Investigator"
    assert [item.label for item in app.text_area] == [
        "Incident / Operations Description"
    ]
    assert not app.selectbox
    assert [button.label for button in app.button] == ["Submit"]


def test_streamlit_entry_point_imports_from_outside_repository(tmp_path):
    environment = os.environ.copy()
    environment.pop("PYTHONPATH", None)
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            f"import runpy; runpy.run_path({str(APP_PATH)!r})",
        ],
        cwd=tmp_path,
        env=environment,
        capture_output=True,
        text=True,
        check=False,
    )

    assert completed.returncode == 0, completed.stderr


def test_missing_mandatory_input_is_rejected_without_backend_calls():
    app = AppTest.from_file(str(APP_PATH)).run()
    app.button[0].click().run()

    assert any(
        "infrastructure operations description" in element.value
        for element in app.error
    )
    assert not app.exception


def test_operational_request_renders_status_without_incident_workflow():
    runtime, planner_calls = make_runtime(intent="POD_STATUS")
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value("Review status for all the pods in our nodes.")
    app.button[0].click().run()

    assert any(item.value == "Infrastructure Status" for item in app.header)
    assert any(item.value == "Pod Status by Node" for item in app.subheader)
    assert "latest_operational_report" in app.session_state
    assert "latest_investigation" not in app.session_state
    assert planner_calls == []
    assert not app.exception


def test_valid_input_invokes_existing_langgraph_workflow():
    description = "The checkout pod is restarting."
    classification = IncidentClassification(
        incident_type="CrashLoopBackOff",
        incident_type_confidence="high",
        resource_kind="Pod",
        resource_name=None,
        resource_confidence="low",
        rationale="The description reports repeated restarts.",
    )
    preparation = make_preparation(
        description=description,
        candidates=[
            ResourceCandidate(
                candidate_id="Pod/checkout",
                resource=Resource(
                    kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"
                ),
                evidence={"phase": "Running"},
            )
        ],
        selected_resource=Resource(
            kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"
        ),
    ).model_copy(update={"classification": classification})
    runtime, planner_calls = make_runtime(preparation=preparation)

    result = run_investigation(
        runtime,
        preparation=preparation,
        resource=preparation.selected_resource,
    )

    assert result.evidence[0].tool_name == "get_pod_details"
    assert result.evidence[0].resource.name == "checkout"
    assert planner_calls[0] == (description, classification)


def test_ambiguous_resource_prompts_and_resumes_with_original_description():
    description = "The frontend application is unavailable and its pod is restarting."
    candidates = [
        ResourceCandidate(
            candidate_id="Pod/frontend-123",
            resource=Resource(
                kind="Pod", namespace=APPROVED_NAMESPACE, name="frontend-123"
            ),
            evidence={"phase": "Running", "containers": [{"restart_count": 2}]},
        ),
        ResourceCandidate(
            candidate_id="Pod/frontend-456",
            resource=Resource(
                kind="Pod", namespace=APPROVED_NAMESPACE, name="frontend-456"
            ),
            evidence={"phase": "Running", "containers": [{"restart_count": 1}]},
        ),
    ]
    preparation = make_preparation(
        candidates=candidates,
        description=description,
    )
    runtime, planner_calls = make_runtime(preparation=preparation)
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(description)
    app.button[0].click().run()

    assert any("Resource clarification required" in item.value for item in app.subheader)
    assert app.session_state["investigation_status"] == "awaiting_resource"
    assert "Your original description is retained." in "\n".join(
        item.value for item in app.caption
    )
    assert len(app.selectbox[0].options) == 3
    app.button[0].click().run()
    assert runtime.intake.prepare_calls == 1
    assert app.text_area[0].value == description
    app.selectbox[0].select(candidates[1].candidate_id)
    app.button[1].click().run()

    assert runtime.intake.verified == [candidates[1].resource]
    assert planner_calls[0][0] == description
    assert planner_calls[0][1].incident_type == "CrashLoopBackOff"
    assert "latest_investigation" in app.session_state
    assert app.session_state["investigation_status"] == "completed"
    assert not app.exception


def test_run_investigation_retries_once_after_bedrock_validation_error(monkeypatch):
    from src.agent.bedrock import InvalidBedrockResponseError
    from src.ui import streamlit_app

    monkeypatch.setattr(streamlit_app.time, "sleep", lambda _seconds: None)
    runtime, _ = make_runtime()
    preparation = make_preparation()
    resource = Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout")
    calls = []

    def fail_once(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise InvalidBedrockResponseError("invalid model assessment")
        return make_result()

    result = run_investigation(
        runtime,
        preparation=preparation,
        resource=resource,
        investigator=fail_once,
    )

    assert len(calls) == 2
    assert result.assessment.confidence == "insufficient"


def test_run_investigation_backs_off_once_after_bedrock_throttling(monkeypatch):
    from src.agent.bedrock import BedrockInvocationError
    from src.ui import streamlit_app

    runtime, _ = make_runtime()
    preparation = make_preparation()
    resource = Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout")
    calls = []
    delays = []

    def throttle_once(*_args, **_kwargs):
        calls.append(True)
        if len(calls) == 1:
            raise BedrockInvocationError("throttled", retryable=True)
        return make_result()

    monkeypatch.setattr(streamlit_app.time, "sleep", delays.append)
    result = run_investigation(
        runtime,
        preparation=preparation,
        resource=resource,
        investigator=throttle_once,
    )

    assert len(calls) == 2
    assert delays == [5]
    assert result.assessment.confidence == "insufficient"


def test_run_investigation_retries_once_after_unsupported_diagnostic_fallback(
    monkeypatch,
):
    from src.ui import streamlit_app
    from src.ui.streamlit_app import _DIAGNOSTIC_VALIDATION_GAP

    monkeypatch.setattr(streamlit_app.time, "sleep", lambda _seconds: None)
    runtime, _ = make_runtime()
    preparation = make_preparation()
    resource = Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout")
    first_result = make_result()
    first_result = first_result.model_copy(
        update={
            "assessment": first_result.assessment.model_copy(
                update={"missing_information": [_DIAGNOSTIC_VALIDATION_GAP]}
            )
        }
    )
    calls = []

    def fallback_once(*_args, **_kwargs):
        calls.append(True)
        return first_result if len(calls) == 1 else make_result()

    result = run_investigation(
        runtime,
        preparation=preparation,
        resource=resource,
        investigator=fallback_once,
    )

    assert len(calls) == 2
    assert _DIAGNOSTIC_VALIDATION_GAP not in result.assessment.missing_information


def test_no_discovered_resources_offers_manual_resource_fallback():
    preparation = make_preparation(candidates=[])
    runtime, planner_calls = make_runtime(preparation=preparation)
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value("The frontend service is unavailable.")
    app.button[0].click().run()

    assert app.selectbox[0].value == ""
    assert "Manual resource name" in [item.label for item in app.text_input]
    app.selectbox[1].select("Pod")
    app.text_input[0].set_value("frontend-manual")
    app.button[1].click().run()

    assert runtime.intake.verified == [
        Resource(
            kind="Pod",
            namespace=APPROVED_NAMESPACE,
            name="frontend-manual",
        )
    ]
    assert planner_calls[0][0] == "The frontend service is unavailable."
    assert "latest_investigation" in app.session_state
    assert app.session_state["investigation_status"] == "completed"
    assert not app.exception


def test_clarification_verification_failure_is_shown_safely():
    preparation = make_preparation(candidates=[])
    runtime, _ = make_runtime(preparation=preparation)

    def fail_verification(*_args, **_kwargs):
        raise ResourceSelectionError("That resource was not found in online-boutique.")

    runtime.intake.verify_selection = fail_verification
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value("The frontend service is unavailable.")
    app.button[0].click().run()
    app.selectbox[1].select("Pod")
    app.text_input[0].set_value("missing-pod")
    app.button[1].click().run()

    assert any("not found in online-boutique" in item.value for item in app.error)
    assert "latest_investigation" not in app.session_state
    assert app.session_state["investigation_status"] == "awaiting_resource"
    assert not app.exception


def test_backend_namespace_mismatch_is_rejected_before_workflow_invocation():
    runtime, _ = make_runtime()

    def forbidden_investigator(*_args, **_kwargs):
        pytest.fail("Investigation must not run for an unauthorized namespace")

    with pytest.raises(ValueError, match="configured Kubernetes namespace"):
        run_investigation(
            runtime,
            preparation=make_preparation(),
            resource=Resource(kind="Pod", namespace="default", name="checkout"),
            investigator=forbidden_investigator,
        )


def test_empty_evidence_and_knowledge_render_with_fallback_messages():
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["latest_investigation"] = make_result().model_dump(mode="json")
    app.session_state["latest_incident_type"] = "Unknown / Other"
    app.run()

    captions = [item.value for item in app.caption]
    assert "No Kubernetes evidence was collected." in captions
    assert "No relevant troubleshooting knowledge was retrieved." in captions
    assert not app.exception


def test_report_renders_findings_evidence_knowledge_and_citations():
    evidence = EvidenceResponse(
        tool_name="get_pod_details",
        status="success",
        resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
        evidence={"phase": "Running"},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )
    knowledge = KnowledgeDocument(
        title="CrashLoop guide",
        section="Logs",
        source="knowledge_base/crashloop.md",
        metadata={},
        content="Inspect previous container logs for startup errors.",
    )
    result = make_result(evidence=[evidence], knowledge=[knowledge])
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["latest_investigation"] = result.model_dump(mode="json")
    app.session_state["latest_incident_type"] = "CrashLoopBackOff"
    app.run()

    rendered = "\n".join(item.value for item in app.text)
    assert "The pod is in CrashLoopBackOff." in rendered
    assert "Review the pod status." in rendered
    assert any(item.label == "Evidence 1: get_pod_details — Pod/checkout (success)" for item in app.expander)
    assert any(item.label == "Knowledge 1: CrashLoop guide" for item in app.expander)
    assert any(
        "AI-generated recommendations" in item.value
        for item in app.info
    )
    assert not app.exception


def test_report_shows_grounded_diagnostic_steps_when_no_fix_is_supported():
    from src.ui.streamlit_app import _fallback_next_steps

    details = EvidenceResponse(
        tool_name="get_pod_details",
        status="success",
        resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
        evidence={"phase": "Running", "restart_count": 8},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )
    logs = EvidenceResponse(
        tool_name="get_container_logs",
        status="success",
        resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
        evidence={"previous_logs": ""},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )
    events = EvidenceResponse(
        tool_name="get_pod_events",
        status="insufficient",
        resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
        evidence={},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )
    guide = KnowledgeDocument(
        title="CrashLoopBackOff Troubleshooting Guide",
        section="Investigation steps",
        source="knowledge_base/01_CrashLoopBackOff",
        metadata={"issue_type": "CrashLoopBackOff"},
        content="Inspect previous logs and recent events.",
    )
    result = make_result(evidence=[details, logs, events], knowledge=[guide])
    result = result.model_copy(
        update={
            "assessment": result.assessment.model_copy(
                update={
                    "confirmed_facts": [],
                    "probable_causes": [],
                    "recommendations": [],
                    "confidence": "insufficient",
                    "missing_information": [
                        "Bedrock's diagnostic claim could not be validated after retry.",
                        "get_pod_events returned insufficient for this pod.",
                    ],
                }
            )
        }
    )

    steps = _fallback_next_steps("CrashLoopBackOff", result)
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["latest_investigation"] = result.model_dump(mode="json")
    app.session_state["latest_incident_type"] = "CrashLoopBackOff"
    app.run()

    rendered = "\n".join(item.value for item in app.text)
    assert len(steps) == 1
    assert "last termination reason" not in rendered
    assert "Pod events were insufficient" in rendered
    assert "No root cause is confirmed" in "\n".join(
        item.value for item in app.info
    ) + rendered
    assert "Bedrock's diagnostic claim" not in rendered
    assert not app.exception


def test_backend_error_mapping_does_not_expose_exception_details():
    from src.agent.bedrock import BedrockInvocationError
    from src.ui.streamlit_app import _friendly_error

    message = _friendly_error(BedrockInvocationError("sensitive-secret-value"))

    assert "Bedrock" in message
    assert "sensitive-secret-value" not in message


def test_invalid_bedrock_response_shows_safe_validation_detail():
    from src.agent.bedrock import InvalidBedrockResponseError
    from src.ui.streamlit_app import _friendly_error

    message = _friendly_error(
        InvalidBedrockResponseError(
            "Bedrock planner returned a repeated completed tool call."
        )
    )

    assert "repeated completed tool call" in message


def test_discovery_error_is_explained_without_exposing_api_details():
    from src.tools.kubernetes import KubernetesDiscoveryError
    from src.ui.streamlit_app import _friendly_error

    message = _friendly_error(
        KubernetesDiscoveryError("API_UNAVAILABLE", "password=private-value")
    )

    assert "Kubernetes resource discovery is unavailable" in message
    assert "private-value" not in message


def test_backend_exception_is_displayed_safely_in_the_ui(monkeypatch):
    from src.agent.bedrock import BedrockInvocationError
    from src.ui import streamlit_app

    messages = []
    monkeypatch.setattr(streamlit_app.st, "error", messages.append)

    streamlit_app._display_error(
        BedrockInvocationError("password=private-value")
    )

    assert len(messages) == 1
    assert "AWS Bedrock could not complete" in messages[0]
    assert "private-value" not in messages[0]


def test_ui_does_not_offer_remediation_controls():
    app = AppTest.from_file(str(APP_PATH)).run()

    assert [button.label for button in app.button] == ["Submit"]
