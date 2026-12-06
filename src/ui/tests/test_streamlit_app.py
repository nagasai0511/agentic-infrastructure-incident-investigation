from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys

import pytest
from streamlit.testing.v1 import AppTest

from src.agent.graph import build_graph
from src.agent.state import (
    Assessment,
    EvidenceResponse,
    ExecutionDetails,
    Finding,
    InvestigationResult,
    KnowledgeDocument,
    Recommendation,
    Resource,
    ToolCall,
)
from src.agent.tools import ToolRegistry
from src.ui.streamlit_app import (
    INCIDENT_TYPES,
    InvestigationRuntime,
    run_investigation,
    validate_inputs,
)
from src.tools.kubernetes.client import APPROVED_NAMESPACE

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"
NOW = datetime.now(timezone.utc)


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
        planned_calls.append(state["incident_description"])
        if state["iterations"] == 0:
            return [
                ToolCall(
                    tool_name="get_pod_details",
                    arguments={
                        "namespace": APPROVED_NAMESPACE,
                        "pod_name": "checkout",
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
    assert [option for option in app.selectbox[1].options] == list(INCIDENT_TYPES)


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

    assert any("valid Kubernetes" in element.value for element in app.error)
    assert not app.exception


def test_valid_input_invokes_existing_langgraph_workflow():
    planner_calls = []
    graph = build_mock_graph(planner_calls)
    runtime = InvestigationRuntime(graph=graph, allowed_namespace=APPROVED_NAMESPACE)

    result = run_investigation(
        runtime,
        namespace=APPROVED_NAMESPACE,
        pod_name="checkout",
        description="The checkout pod is restarting.",
        incident_type="CrashLoopBackOff",
    )

    assert result.evidence[0].tool_name == "get_pod_details"
    assert result.evidence[0].resource.name == "checkout"
    assert "Incident type: CrashLoopBackOff" in planner_calls[0]


@pytest.mark.parametrize(
    ("namespace", "pod_name", "description", "expected"),
    [
        ("default", "checkout", "Incident", "configured Kubernetes namespace"),
        (APPROVED_NAMESPACE, "", "Incident", "valid Kubernetes"),
        (APPROVED_NAMESPACE, "bad/name", "Incident", "valid Kubernetes"),
        (APPROVED_NAMESPACE, "checkout", "  ", "incident description"),
    ],
)
def test_invalid_user_input_is_rejected(
    namespace, pod_name, description, expected
):
    error = validate_inputs(
        namespace=namespace,
        pod_name=pod_name,
        description=description,
        incident_type="CrashLoopBackOff",
        allowed_namespace=APPROVED_NAMESPACE,
    )

    assert error is not None
    assert expected in error


def test_backend_namespace_mismatch_is_rejected_before_workflow_invocation():
    graph = build_mock_graph([])

    def forbidden_investigator(*_args, **_kwargs):
        pytest.fail("Investigation must not run for an unauthorized namespace")

    runtime = InvestigationRuntime(graph=graph, allowed_namespace=APPROVED_NAMESPACE)
    with pytest.raises(ValueError, match="configured Kubernetes namespace"):
        run_investigation(
            runtime,
            namespace="default",
            pod_name="checkout",
            description="Incident",
            incident_type="CrashLoopBackOff",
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


def test_backend_error_mapping_does_not_expose_exception_details():
    from src.agent.bedrock import BedrockInvocationError
    from src.ui.streamlit_app import _friendly_error

    message = _friendly_error(BedrockInvocationError("sensitive-secret-value"))

    assert "Bedrock" in message
    assert "sensitive-secret-value" not in message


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

    assert [button.label for button in app.button] == ["Investigate"]
