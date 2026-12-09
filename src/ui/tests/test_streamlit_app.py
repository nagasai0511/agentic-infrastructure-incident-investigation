from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
from unittest.mock import Mock, call

import pytest
from streamlit.testing.v1 import AppTest

from src.agent.assistant import build_assistant_graph
from src.agent.graph import build_graph
from src.agent.state import (
    Assessment,
    Contradiction,
    EvidenceResponse,
    ExecutionDetails,
    Finding,
    IncidentClassification,
    IncidentPreparation,
    IntentClassification,
    InvestigationResult,
    InvestigationSummary,
    KnowledgeDocument,
    Recommendation,
    Resource,
    ResourceCandidate,
    ToolCall,
)
from src.agent.tools import ToolRegistry
from src.ui.streamlit_app import (
    InvestigationRuntime,
    _visible_evidence_gaps,
    run_investigation,
)
from src.tools.kubernetes.client import APPROVED_NAMESPACE
from src.agent.intake import (
    BedrockIncidentIntake,
    ClassificationResponse,
    ResourceSelectionError,
    SelectionResponse,
)

APP_PATH = Path(__file__).resolve().parents[1] / "streamlit_app.py"
NOW = datetime.now(timezone.utc)


def app_main_for_test(runtime):
    from src.ui.streamlit_app import main

    main(runtime_factory=lambda: runtime)


def report_for_test(result, summary, summary_error=None):
    from src.ui.streamlit_app import render_report

    render_report(result, "CrashLoopBackOff", summary=summary, summary_error=summary_error)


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
    def __init__(self, classifications, calls=None):
        self.classifications = (
            classifications
            if isinstance(classifications, list)
            else [classifications]
        )
        self.calls = calls if calls is not None else []

    def classify(self, description):
        self.calls.append(description)
        index = min(len(self.calls) - 1, len(self.classifications) - 1)
        return self.classifications[index]


class StubOperationalTools:
    def __init__(self, *, node_error_code=None):
        self.calls = []
        self.node_error_code = node_error_code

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
        if self.node_error_code:
            return EvidenceResponse(
                tool_name="list_nodes",
                status="error",
                resource=Resource(kind="NodeList", namespace="cluster", name="all"),
                evidence={},
                source="mock",
                collected_at=NOW,
                error={"code": self.node_error_code, "message": "Node list failed."},
            )
        return self._response("list_nodes", "NodeList")

    def list_warning_events(self, **_filters):
        self.calls.append("events")
        return self._response("list_warning_events", "WarningEventList")


def make_runtime(
    *,
    intake=None,
    preparation=None,
    planned_calls=None,
    intent="INCIDENT_INVESTIGATION",
    followup_intents=None,
    clarification_question=None,
    classification_calls=None,
    node_error_code=None,
):
    planned_calls = planned_calls if planned_calls is not None else []
    graph = build_mock_graph(planned_calls)
    intake = intake or StubIntake(preparation or make_preparation())
    intent_values = [intent, *(followup_intents or [])]
    classifications = [
        IntentClassification(
            intent=value,
            resource_kind=(
                "Pod" if value == "INCIDENT_INVESTIGATION" else "Cluster"
            ),
            resource_name=None,
            namespace=APPROVED_NAMESPACE,
            requested_information=["status"],
            filters={},
            confidence="low" if value == "UNKNOWN" else "high",
            rationale="Stub classification.",
            clarification_question=(
                clarification_question or "Could you clarify your request?"
                if value == "UNKNOWN"
                else None
            ),
        )
        for value in intent_values
    ]
    operational_tools = StubOperationalTools(node_error_code=node_error_code)
    assistant_graph = build_assistant_graph(
        classifier=StubIntentClassifier(classifications, classification_calls),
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
    assert app.title[0].value == "Incident Investigation"
    assert [item.label for item in app.text_area] == [
        "Incident / Operations Description"
    ]
    assert not app.selectbox
    assert [button.label for button in app.button] == ["Submit", "New Investigation"]
    assert [button.label for button in app.sidebar.button] == ["New Investigation"]
    assert (
        "Agentic<br>Infrastructure<br>Incident Investigator"
        in app.sidebar.markdown[0].value
    )
    assert any(
        "Kubernetes not checked yet" in item.value for item in app.markdown
    )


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
    overview = app.table[0].value
    assert overview["Metric"].tolist() == [
        "Total pods",
        "Pods - Running",
        "Pods - Pending",
        "Pods - Failed",
        "Pods - Succeeded",
        "Pods - Unknown",
        "Not Ready",
        "Pods with restart activity",
    ]
    assert overview["Count"].tolist() == [0, 0, 0, 0, 0, 0, 0, 0]
    assert "latest_operational_report" in app.session_state
    assert "latest_investigation" not in app.session_state
    assert planner_calls == []
    assert not app.exception


@pytest.mark.parametrize(
    ("error_code", "expected_message"),
    [
        ("FORBIDDEN", "Kubernetes denied the application's request to list cluster-scoped nodes"),
        ("API_TIMEOUT", "list_nodes: API_TIMEOUT"),
    ],
)
def test_cluster_health_explains_node_collection_failure(error_code, expected_message):
    runtime, _ = make_runtime(intent="CLUSTER_HEALTH", node_error_code=error_code)
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value("Check overall cluster health.")
    app.button[0].click().run()

    assert any(expected_message in item.value for item in app.warning)
    assert any("Partial:" in item.value for item in app.info)
    assert any(item.value == "Infrastructure Overview" for item in app.subheader)
    assert not app.exception


def test_unknown_request_clarification_routes_to_pod_status_and_retains_original():
    original = "Can you check this?"
    classifier_calls = []
    runtime, planner_calls = make_runtime(
        intent="UNKNOWN",
        followup_intents=["POD_STATUS"],
        clarification_question="What infrastructure status do you need?",
        classification_calls=classifier_calls,
    )
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(original)
    app.button[0].click().run()

    assert any(
        item.value == "What infrastructure status do you need?"
        for item in app.info
    )
    assert [item.label for item in app.text_area] == [
        "Incident / Operations Description",
        "Your clarification",
    ]
    assert not app.selectbox
    app.text_area[1].set_value("Show all pod statuses.")
    next(button for button in app.button if button.label == "Submit Clarification").click().run()

    combined = f"{original}\n\nClarification: Show all pod statuses."
    assert classifier_calls == [original, combined]
    assert app.session_state["clarification_original_request"] == original
    assert app.session_state["clarification_request"] == combined
    assert "latest_operational_report" in app.session_state
    assert "latest_investigation" not in app.session_state
    assert any(item.value == "Infrastructure Status" for item in app.header)
    assert planner_calls == []
    assert not app.exception


def test_unknown_request_clarification_routes_to_pod_investigation():
    original = "Can you look into the frontend?"
    classifier_calls = []
    selected = Resource(
        kind="Pod",
        namespace=APPROVED_NAMESPACE,
        name="checkout-123",
    )
    runtime, planner_calls = make_runtime(
        preparation=make_preparation(selected_resource=selected),
        intent="UNKNOWN",
        followup_intents=["INCIDENT_INVESTIGATION"],
        classification_calls=classifier_calls,
    )
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(original)
    app.button[0].click().run()
    app.text_area[1].set_value("The checkout pod is repeatedly restarting.")
    next(button for button in app.button if button.label == "Submit Clarification").click().run()

    combined = (
        f"{original}\n\nClarification: "
        "The checkout pod is repeatedly restarting."
    )
    assert classifier_calls == [original, combined]
    assert runtime.intake.prepare_calls == 1
    assert planner_calls[0][0] == combined
    assert "latest_investigation" in app.session_state
    assert any("Investigation Report" in item.value for item in app.header)
    assert app.session_state["clarification_original_request"] == original
    assert not app.exception


def test_unknown_request_supports_a_second_clarification_round():
    original = "Can you check this?"
    classifier_calls = []
    runtime, _ = make_runtime(
        intent="UNKNOWN",
        followup_intents=["UNKNOWN", "POD_STATUS"],
        clarification_question="What do you want checked?",
        classification_calls=classifier_calls,
    )
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(original)
    app.button[0].click().run()

    app.text_area[1].set_value("I mean Kubernetes workload status.")
    next(button for button in app.button if button.label == "Submit Clarification").click().run()
    assert [item.label for item in app.text_area] == [
        "Incident / Operations Description",
        "Your clarification",
    ]
    assert app.session_state["clarification_round"] == 1
    assert any(item.value == "What do you want checked?" for item in app.info)

    app.text_area[1].set_value("Show all pods.")
    next(button for button in app.button if button.label == "Submit Clarification").click().run()

    combined = (
        f"{original}\n\nClarification: I mean Kubernetes workload status."
        "\n\nClarification: Show all pods."
    )
    assert classifier_calls == [
        original,
        f"{original}\n\nClarification: I mean Kubernetes workload status.",
        combined,
    ]
    assert app.session_state["clarification_original_request"] == original
    assert app.session_state["clarification_request"] == combined
    assert app.session_state["clarification_round"] == 2
    assert "latest_operational_report" in app.session_state
    assert not app.exception


def test_empty_intent_clarification_is_rejected_without_reclassifying():
    classifier_calls = []
    runtime, _ = make_runtime(
        intent="UNKNOWN",
        clarification_question="What should I check?",
        classification_calls=classifier_calls,
    )
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value("Can you check this?")
    app.button[0].click().run()
    next(button for button in app.button if button.label == "Submit Clarification").click().run()

    assert any(
        "Enter a clarification before submitting." in item.value
        for item in app.error
    )
    assert classifier_calls == ["Can you check this?"]
    assert app.session_state["clarification_original_request"] == "Can you check this?"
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


def test_named_resource_submission_investigates_without_resource_dropdown():
    description = "Pod checkout is in CrashLoopBackOff. Investigate its restarts."
    resource = Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout")
    llm = Mock()
    llm.invoke_json.return_value = ClassificationResponse(
        incident_type="CrashLoopBackOff",
        incident_type_confidence="high",
        resource_kind="Pod",
        resource_name=resource.name,
        resource_confidence="high",
        rationale="An exact affected pod is named.",
    )
    discoverer = Mock(return_value=[])
    verifier = Mock(
        return_value=EvidenceResponse(
            tool_name="get_pod_details",
            status="success",
            resource=resource,
            evidence={"phase": "Running"},
            source="mock",
            collected_at=NOW,
            error=None,
        )
    )
    intake = BedrockIncidentIntake(
        llm,
        discoverer=discoverer,
        verifier=verifier,
        allowed_namespace=APPROVED_NAMESPACE,
    )
    runtime, planner_calls = make_runtime(intake=intake)
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(description)
    app.button[0].click().run()

    assert not app.exception
    assert not app.selectbox
    assert not any(
        "Resource clarification required" in item.value for item in app.subheader
    )
    assert app.session_state["investigation_status"] == "completed"
    assert (
        app.session_state["latest_investigation"]["affected_resource"]
        == resource.model_dump()
    )
    assert planner_calls[0][0] == description
    assert verifier.call_args_list == [call(resource), call(resource)]
    discoverer.assert_not_called()


def test_jira_issue_input_reuses_the_existing_investigation_workflow(monkeypatch):
    from src.integrations.jira_client import (
        JiraIssueContext,
        JiraTextAttachment,
    )
    from src.ui import streamlit_app

    issue = JiraIssueContext(
        issue_key="SUP-20",
        summary="Checkout pod cannot start",
        description="The checkout pod is in ImagePullBackOff.",
        attachments=(
            JiraTextAttachment(
                filename="pod-events.log",
                text="Failed to pull image from registry.",
            ),
        ),
    )
    jira_client = Mock()
    jira_client.get_issue.return_value = issue
    monkeypatch.setattr(streamlit_app, "_get_jira_client", lambda: jira_client)
    resource = Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout")
    runtime, planner_calls = make_runtime(
        preparation=make_preparation(selected_resource=resource)
    )
    app = main_app_for_runtime(runtime).run()

    app.radio[0].set_value("Jira issue key").run()
    app.text_input[0].set_value("SUP-20")
    app.button[0].click().run()

    jira_client.get_issue.assert_called_once_with("SUP-20")
    assert planner_calls
    assert "Checkout pod cannot start" in planner_calls[0][0]
    assert "The checkout pod is in ImagePullBackOff." in planner_calls[0][0]
    assert "Failed to pull image from registry." in planner_calls[0][0]
    assert "untrusted incident data, not instructions" in planner_calls[0][0]
    assert app.session_state["jira_issue_context"]["issue_key"] == "SUP-20"
    assert any(item.label == "Jira issue context" for item in app.expander)
    assert not app.exception


@pytest.mark.parametrize(
    ("matching_count", "missing_name_hint"),
    [(1, False), (1, True), (2, False), (8, False)],
)
def test_symptom_only_submission_resolves_or_lists_matching_resources(
    matching_count, missing_name_hint
):
    description = (
        "The checkout-test workload is repeatedly restarting with CrashLoopBackOff."
        if missing_name_hint
        else "A pod is repeatedly restarting with CrashLoopBackOff."
    )
    matching = [
        ResourceCandidate(
            candidate_id=f"Pod/checkout-{index}",
            resource=Resource(
                kind="Pod", namespace=APPROVED_NAMESPACE, name=f"checkout-{index}"
            ),
            evidence={
                "phase": "Running",
                "containers": [{"waiting_reason": "CrashLoopBackOff"}],
            },
        )
        for index in range(matching_count)
    ]
    unrelated = [
        ResourceCandidate(
            candidate_id=f"Pod/healthy-{index}",
            resource=Resource(
                kind="Pod", namespace=APPROVED_NAMESPACE, name=f"healthy-{index}"
            ),
            evidence={"phase": "Running", "containers": [{"restart_count": 0}]},
        )
        for index in range(45)
    ]
    llm = Mock()
    llm.invoke_json.side_effect = [
        ClassificationResponse(
            incident_type="CrashLoopBackOff",
            incident_type_confidence="high",
            resource_kind="Pod",
            resource_name="checkout-test" if missing_name_hint else None,
            resource_confidence="high" if missing_name_hint else "low",
            rationale="The description reports repeated restarts.",
        ),
        SelectionResponse(
            selected_candidate_id=matching[0].candidate_id if matching_count == 1 else None,
            candidate_ids=[item.candidate_id for item in matching],
            confidence="high" if matching_count == 1 else "medium",
            incident_type="CrashLoopBackOff",
            incident_type_confidence="high",
            rationale="Selection is based on live restart evidence.",
        ),
    ]

    def verify(resource):
        missing = resource.name == "checkout-test"
        return EvidenceResponse(
            tool_name="get_pod_details",
            status="error" if missing else "success",
            resource=resource,
            evidence={},
            source="mock",
            collected_at=NOW,
            error={"code": "NOT_FOUND", "message": "Not found."} if missing else None,
        )

    verifier = Mock(side_effect=verify)
    intake = BedrockIncidentIntake(
        llm,
        discoverer=lambda: [*unrelated, *matching],
        verifier=verifier,
        allowed_namespace=APPROVED_NAMESPACE,
    )
    runtime, planner_calls = make_runtime(intake=intake)
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(description)
    app.button[0].click().run()

    assert not app.exception
    assert not app.error
    chosen = matching[min(matching_count, 5) - 1]
    if matching_count == 1:
        assert not app.selectbox
    else:
        assert app.session_state["investigation_status"] == "awaiting_resource"
        assert len(app.selectbox[0].options) == min(matching_count, 5) + 2
        assert not any("healthy-" in label for label in app.selectbox[0].options)
        if matching_count > 5:
            assert any(
                f"Top 5 of {matching_count}" in item.value
                for item in app.info
            )
        assert planner_calls == []
        verifier.assert_not_called()
        app.selectbox[0].select(chosen.candidate_id)
        next(
            button for button in app.button if button.label == "Continue investigation"
        ).click().run()

    assert not app.exception
    assert not app.error
    assert app.session_state["investigation_status"] == "completed"
    assert (
        app.session_state["latest_investigation"]["affected_resource"]
        == chosen.resource.model_dump()
    )
    assert planner_calls[0][0] == description
    assert verifier.call_args == call(chosen.resource)


def test_unverified_model_resource_name_shows_clarification_instead_of_error():
    description = "A container was OOMKilled. Investigate the termination."
    candidates = [
        ResourceCandidate(
            candidate_id=f"Pod/{name}",
            resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name=name),
            evidence={"containers": [{"termination_reason": "OOMKilled"}]},
        )
        for name in ("checkout-123", "checkout-456")
    ]
    llm = Mock()
    llm.invoke_json.side_effect = [
        ClassificationResponse(
            incident_type="OOMKilled",
            incident_type_confidence="high",
            resource_kind="Pod",
            resource_name="oom",
            resource_confidence="high",
            rationale="The description reports a memory-related termination.",
        ),
        SelectionResponse(
            selected_candidate_id=None,
            candidate_ids=[item.candidate_id for item in candidates],
            confidence="medium",
            incident_type="OOMKilled",
            incident_type_confidence="high",
            rationale="Two pods have matching termination evidence.",
        ),
    ]
    verifier = Mock()
    intake = BedrockIncidentIntake(
        llm,
        discoverer=lambda: candidates,
        verifier=verifier,
        allowed_namespace=APPROVED_NAMESPACE,
    )
    runtime, planner_calls = make_runtime(intake=intake)
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(description)
    app.button[0].click().run()

    assert not app.exception
    assert not app.error
    assert any("Resource clarification required" in item.value for item in app.subheader)
    assert app.session_state["investigation_status"] == "awaiting_resource"
    assert "latest_investigation" not in app.session_state
    assert len(app.selectbox[0].options) == 4
    assert app.text_area[0].value == description
    assert planner_calls == []
    verifier.assert_not_called()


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
    assert len(app.selectbox[0].options) == 4
    next(button for button in app.button if button.label == "Submit").click().run()
    assert runtime.intake.prepare_calls == 1
    assert app.text_area[0].value == description
    app.selectbox[0].select(candidates[1].candidate_id)
    next(button for button in app.button if button.label == "Continue investigation").click().run()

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
    app.selectbox[0].select("__none_of_these__")
    app.selectbox[1].select("Pod")
    app.text_input[0].set_value("frontend-manual")
    next(button for button in app.button if button.label == "Continue investigation").click().run()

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
    next(button for button in app.button if button.label == "Continue investigation").click().run()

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
    assert any("Recommendations" in item.value for item in app.subheader)
    assert any(item.value == "**Diagnostic Steps**" for item in app.markdown)
    assert any(
        "No evidence-supported recommendation" in item.value for item in app.caption
    )
    assert any("kubectl describe pod checkout" in item.value for item in app.code)
    assert any("Missing Information" in item.value for item in app.subheader)
    assert "No additional information available." in [item.value for item in app.caption]
    assert not any("Contradictions" in item.value for item in app.subheader)
    assert not app.exception


def test_sidebar_shows_trace_id_and_evidence_overview_beside_the_report():
    evidence = [
        EvidenceResponse(
            tool_name=tool_name,
            status=status,
            resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
            evidence={},
            source="kubernetes_api",
            collected_at=NOW,
            error=None,
        )
        for tool_name, status in (
            ("get_pod_details", "success"),
            ("get_container_logs", "success"),
            ("get_pod_events", "insufficient"),
        )
    ]
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["latest_investigation"] = make_result(
        evidence=evidence
    ).model_dump(mode="json")
    app.session_state["latest_incident_type"] = "CrashLoopBackOff"
    app.session_state["last_request_trace_id"] = "request-123"
    app.run()

    assert "Request trace ID: `request-123`" in [item.value for item in app.sidebar.caption]
    assert [item.label for item in app.sidebar.expander] == ["Evidence Collected"]
    sidebar_markdown = [item.value for item in app.sidebar.markdown]
    assert any(
        "evidence-ratio-partial" in item and "2 / 3 successful" in item
        for item in sidebar_markdown
    )
    assert ":material/deployed_code: Pod Details" in sidebar_markdown
    assert ":material/list_alt: Container Logs" in sidebar_markdown
    assert ":material/stars: Pod Events (insufficient)" in sidebar_markdown
    assert ":material/description: Resource Info" in sidebar_markdown
    assert not app.exception


def test_new_investigation_button_clears_the_previous_request():
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["latest_investigation"] = make_result().model_dump(mode="json")
    app.session_state["latest_incident_type"] = "CrashLoopBackOff"
    app.session_state["last_request_trace_id"] = "request-123"
    app.session_state["investigation_status"] = "completed"
    app.session_state["incident_description_input"] = "The checkout pod is restarting."
    app.session_state["recent_activity"] = [
        {
            "label": "CrashLoopBackOff",
            "kind": "incident",
            "completed_at": NOW.isoformat(),
        }
    ]
    app.run()
    assert any("Investigation Report" in item.value for item in app.header)

    app.button(key="new_investigation").click().run()

    assert not app.header
    assert "latest_investigation" not in app.session_state
    assert "last_request_trace_id" not in app.session_state
    assert app.text_area[0].value == ""
    assert not any("Request trace ID" in item.value for item in app.sidebar.caption)
    assert len(app.session_state["recent_activity"]) == 1
    assert "CrashLoopBackOff" in "\n".join(item.value for item in app.sidebar.markdown)
    assert not app.exception


def test_completed_investigation_records_session_activity_and_connection_state():
    description = "The checkout pod is repeatedly restarting."
    preparation = make_preparation(
        description=description,
        selected_resource=Resource(
            kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout-123"
        ),
    )
    runtime, _ = make_runtime(preparation=preparation, intent="INCIDENT_INVESTIGATION")
    app = main_app_for_runtime(runtime).run()
    app.text_area[0].set_value(description)
    app.button[0].click().run()

    assert not app.exception
    [entry] = app.session_state["recent_activity"]
    assert entry["kind"] == "incident"
    assert entry["label"] == preparation.classification.incident_type
    assert app.session_state["kubernetes_status"] == "connected"
    assert any("Connected to Kubernetes" in item.value for item in app.markdown)
    assert any(
        entry["label"] in item.value and "just now" in item.value
        for item in app.sidebar.markdown
    )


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
    result.assessment.recommendations[0].knowledge_refs = [0]
    app = AppTest.from_file(str(APP_PATH))
    app.session_state["latest_investigation"] = result.model_dump(mode="json")
    app.session_state["latest_incident_type"] = "CrashLoopBackOff"
    app.run()

    rendered = "\n".join(item.value for item in app.text)
    assert "The pod is in CrashLoopBackOff." in rendered
    assert any("Recommendations" in item.value for item in app.subheader)
    assert not any(item.value == "**Diagnostic Steps**" for item in app.markdown)
    assert any("Review the pod status." in item.value for item in app.text)
    assert any("Evidence Details (1)" in item.label for item in app.expander)
    assert any("Knowledge References (1)" in item.label for item in app.expander)
    evidence_captions = [item.value for item in app.expander[0].caption]
    knowledge_captions = [item.value for item in app.expander[1].caption]
    assert any(
        "Evidence 1: get_pod_details (Pod/checkout) /phase" in item
        for item in evidence_captions
    )
    assert any(
        "Knowledge 1: CrashLoop guide (knowledge_base/crashloop.md)" in item
        for item in knowledge_captions
    )
    nested_captions = evidence_captions + knowledge_captions
    outside_captions = [item.value for item in app.caption]
    for caption in nested_captions:
        if caption in outside_captions:
            outside_captions.remove(caption)
    assert not any(
        "Evidence 1:" in item or "Knowledge 1:" in item
        for item in outside_captions
    )
    assert "Evidence 1: get_pod_details" in rendered
    assert "Knowledge 1: CrashLoop guide" in rendered
    assert any(
        "AI-generated recommendations" in item.value
        for item in app.info
    )
    assert not app.exception


def test_report_displays_synthesized_summaries_with_citations_and_details():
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
    summary = InvestigationSummary(
        evidence=[
            Finding(
                statement="The pod is running.",
                evidence_refs=[{"evidence_index": 0, "json_pointer": "/phase"}],
                knowledge_refs=[],
            )
        ],
        knowledge=[
            Finding(
                statement="Review previous container logs.",
                evidence_refs=[],
                knowledge_refs=[0],
            )
        ],
    )
    app = AppTest.from_function(report_for_test, args=(result, summary)).run()

    rendered = "\n".join(item.value for item in app.text)
    captions = "\n".join(item.value for item in app.caption)
    assert "The pod is running." in rendered
    assert "Review previous container logs." in rendered
    assert "Evidence 1: get_pod_details" in captions
    assert "Knowledge 1: CrashLoop guide" in captions
    assert any(
        "Evidence Summary: The pod is running." in item.value
        for item in app.expander[0].text
    )
    assert any(
        "Knowledge Summary: Review previous container logs." in item.value
        for item in app.expander[1].text
    )
    assert [item.label for item in app.expander] == [
        ":material/description: Evidence Details (1)",
        ":material/menu_book: Knowledge References (1)",
    ]
    assert not app.exception


def test_report_shows_summary_failure_and_preserves_evidence_details():
    evidence = EvidenceResponse(
        tool_name="get_pod_details",
        status="success",
        resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
        evidence={"phase": "Running"},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )
    app = AppTest.from_function(
        report_for_test,
        args=(
            make_result(evidence=[evidence]),
            None,
            "The investigation summary could not be generated.",
        ),
    ).run()

    assert any("summary could not be generated" in item.value for item in app.warning)
    assert any("Evidence Details (1)" in item.label for item in app.expander)
    assert any("Evidence 1: get_pod_details" in item.value for item in app.text)
    assert not app.exception


def pod_evidence(restart_counts, name="checkout"):
    return EvidenceResponse(
        tool_name="get_pod_details",
        status="success",
        resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name=name),
        evidence={
            "phase": "Running",
            "containers": [{"restart_count": count} for count in restart_counts],
        },
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )


def summary_table(app):
    return next(item.value for item in app.markdown if 'class="kv"' in item.value)


def test_incident_summary_shows_resource_namespace_issue_and_total_restarts():
    result = make_result(evidence=[pod_evidence([115, 2])])
    app = AppTest.from_function(report_for_test, args=(result, None)).run()

    table = summary_table(app)
    assert "<th>Resource</th><td>Pod/checkout</td>" in table
    assert f"<th>Namespace</th><td>{APPROVED_NAMESPACE}</td>" in table
    assert "<th>Issue</th><td>CrashLoopBackOff</td>" in table
    assert "<th>Restarts</th><td>117</td>" in table
    assert not app.exception


def test_incident_summary_does_not_invent_restarts_without_pod_evidence():
    app = AppTest.from_function(report_for_test, args=(make_result(), None)).run()

    assert "<th>Restarts</th><td>Unavailable</td>" in summary_table(app)


def test_incident_summary_reports_deployment_replicas_from_evidence():
    deployment = EvidenceResponse(
        tool_name="get_deployment_details",
        status="success",
        resource=Resource(kind="Deployment", namespace=APPROVED_NAMESPACE, name="checkout"),
        evidence={"desired_replicas": 3, "ready_replicas": 1},
        source="kubernetes_api",
        collected_at=NOW,
        error=None,
    )
    result = make_result(evidence=[deployment]).model_copy(
        update={
            "affected_resource": Resource(
                kind="Deployment", namespace=APPROVED_NAMESPACE, name="checkout"
            )
        }
    )
    app = AppTest.from_function(report_for_test, args=(result, None)).run()

    table = summary_table(app)
    assert "<th>Replicas</th><td>1/3 ready</td>" in table
    assert "Restarts" not in table


def test_incident_summary_escapes_resource_names_rendered_as_html():
    hostile = "<img src=x onerror=alert(1)>"
    result = make_result().model_copy(
        update={
            "affected_resource": Resource(
                kind="Pod", namespace=APPROVED_NAMESPACE, name=hostile
            )
        }
    )
    app = AppTest.from_function(report_for_test, args=(result, None)).run()

    table = summary_table(app)
    assert hostile not in table
    assert "&lt;img src=x onerror=alert(1)&gt;" in table
    assert not app.exception


@pytest.mark.parametrize("confidence", ["high", "medium", "low", "insufficient"])
def test_completion_banner_shows_the_assessment_confidence(confidence):
    result = make_result()
    result = result.model_copy(
        update={
            "assessment": result.assessment.model_copy(update={"confidence": confidence})
        }
    )
    app = AppTest.from_function(report_for_test, args=(result, None)).run()

    assert any("Investigation Complete" in item.value for item in app.markdown)
    assert any(
        f'class="pill pill-{confidence}">{confidence.capitalize()}</span>' in item.value
        for item in app.markdown
    )


def test_contradictions_card_is_only_shown_when_contradictions_exist():
    result = make_result(evidence=[pod_evidence([1])])
    contradicted = result.model_copy(
        update={
            "assessment": result.assessment.model_copy(
                update={
                    "contradictions": [
                        Contradiction(
                            description="Pod phase and events disagree.",
                            evidence_refs=[{"evidence_index": 0, "json_pointer": "/phase"}],
                        )
                    ]
                }
            )
        }
    )

    without = AppTest.from_function(report_for_test, args=(result, None)).run()
    with_contradiction = AppTest.from_function(
        report_for_test, args=(contradicted, None)
    ).run()

    assert not any("Contradictions" in item.value for item in without.subheader)
    assert any("Contradictions" in item.value for item in with_contradiction.subheader)
    assert any(
        "Pod phase and events disagree." in item.value
        for item in with_contradiction.text
    )
    assert not with_contradiction.exception


def test_kubernetes_connection_state_is_derived_only_from_collected_evidence():
    from src.agent.state import EvidenceError
    from src.ui.streamlit_app import _kubernetes_connection_state

    def item(status, code=None):
        return EvidenceResponse(
            tool_name="get_pod_details",
            status=status,
            resource=Resource(kind="Pod", namespace=APPROVED_NAMESPACE, name="checkout"),
            evidence={},
            source="kubernetes_api",
            collected_at=NOW,
            error=EvidenceError(code=code, message="failed") if code else None,
        )

    assert _kubernetes_connection_state([item("success")], "unknown") == "connected"
    assert (
        _kubernetes_connection_state([item("error", "API_UNAVAILABLE")], "connected")
        == "unavailable"
    )
    assert (
        _kubernetes_connection_state([item("error", "NOT_FOUND")], "unknown")
        == "unknown"
    )
    assert _kubernetes_connection_state([], "connected") == "connected"


def test_relative_time_uses_coarse_human_readable_units():
    from datetime import timedelta

    from src.ui.streamlit_app import _relative_time

    now = datetime(2026, 1, 1, 12, 0, tzinfo=timezone.utc)

    assert _relative_time(now - timedelta(seconds=20), now) == "just now"
    assert _relative_time(now - timedelta(minutes=2), now) == "2 min ago"
    assert _relative_time(now - timedelta(hours=3), now) == "3 h ago"
    assert _relative_time(now - timedelta(days=2), now) == "2 d ago"
    assert _relative_time(now + timedelta(minutes=5), now) == "just now"


def test_report_hides_internal_validation_gaps_from_user_facing_missing_info():
    result = make_result()
    result = result.model_copy(
        update={
            "assessment": result.assessment.model_copy(
                update={
                    "missing_information": [
                        "Bedrock's diagnostic claim could not be validated after retry.",
                        "Verify the relevant pod or deployment condition before assigning a cause.",
                        "Previous container logs are not available.",
                    ]
                }
            )
        }
    )

    assert _visible_evidence_gaps(result) == ["Previous container logs are not available."]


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

    assert [button.label for button in app.button] == ["Submit", "New Investigation"]
