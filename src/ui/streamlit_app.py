"""Simple Streamlit interface for the existing incident investigation graph."""

import logging
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from chromadb.errors import ChromaError
from streamlit.delta_generator import DeltaGenerator

from src.agent.application import (
    build_bedrock_assistant_graph,
    build_bedrock_graph,
    build_bedrock_intake,
)
from src.agent.assistant import run_assistant
from src.agent.bedrock import (
    BedrockConfigurationError,
    BedrockError,
    BedrockInvocationError,
    BedrockLLM,
    InvalidBedrockResponseError,
    BedrockSettings,
    create_chat_model,
    sanitize_for_prompt,
)
from src.agent.graph import investigate
from src.agent.intake import BedrockIncidentIntake, ResourceSelectionError
from src.agent.state import (
    AssistantResponse,
    IntentClassification,
    IncidentPreparation,
    InvestigationResult,
    InvestigationSummary,
    OperationalReport,
    Resource,
)
from src.agent.tracing import (
    begin_request_trace,
    end_request_trace,
    fingerprint,
    trace_event,
)
from src.rag.agent_adapter import make_retriever
from src.rag.embeddings import BGEEmbedder
from src.rag.store import ChromaStore
from src.tools.kubernetes import (
    KubernetesConfigurationError,
    KubernetesDiscoveryError,
    KubernetesSettings,
    build_kubernetes_tool_registry,
)

LOGGER = logging.getLogger(__name__)
RAG_DATABASE = PROJECT_ROOT / "src" / "rag" / "db"
_REMINDER = (
    "These findings are AI-generated recommendations. Review the evidence and "
    "validate the suggested actions before making infrastructure changes."
)
_DIAGNOSTIC_VALIDATION_GAP = (
    "Bedrock's diagnostic claim could not be validated against successful live "
    "evidence after one correction attempt."
)


@dataclass(frozen=True)
class InvestigationRuntime:
    graph: object
    intake: BedrockIncidentIntake
    allowed_namespace: str
    assistant_graph: object


@st.cache_resource(show_spinner=False)
def _get_rag_retriever():
    store = ChromaStore(RAG_DATABASE, BGEEmbedder())
    return make_retriever(store)


def _lazy_rag_retriever(state):
    return _get_rag_retriever()(state)


@st.cache_resource(show_spinner=False)
def get_runtime() -> InvestigationRuntime:
    """Initialize reusable backend clients once per Streamlit process."""
    bedrock_settings = BedrockSettings.from_environment()
    kubernetes_settings = KubernetesSettings.from_environment()
    registry = build_kubernetes_tool_registry(settings=kubernetes_settings)
    chat_model = create_chat_model(bedrock_settings)
    llm = BedrockLLM(chat_model)
    graph = build_bedrock_graph(
        registry=registry,
        retriever=_lazy_rag_retriever,
        settings=bedrock_settings,
        chat_model=chat_model,
    )
    intake = build_bedrock_intake(llm=llm, settings=kubernetes_settings)
    assistant_graph = build_bedrock_assistant_graph(
        llm=llm,
        intake=intake,
        settings=kubernetes_settings,
        investigation_graph=graph,
    )
    return InvestigationRuntime(
        graph=graph,
        intake=intake,
        allowed_namespace=registry.approved_namespace,
        assistant_graph=assistant_graph,
    )


def run_investigation(
    runtime: InvestigationRuntime,
    *,
    preparation: IncidentPreparation,
    resource: Resource,
    investigator: Callable[..., InvestigationResult] = investigate,
) -> InvestigationResult:
    if resource.namespace != runtime.allowed_namespace:
        raise ValueError("Only the configured Kubernetes namespace is allowed.")
    validation_retry_used = False
    throttling_retry_used = False
    for _attempt in range(3):
        try:
            result = investigator(
                runtime.graph,
                incident_description=preparation.incident_description,
                affected_resource=resource,
                incident_classification=preparation.classification,
            )
        except InvalidBedrockResponseError as error:
            if validation_retry_used:
                raise
            validation_retry_used = True
            LOGGER.warning(
                "Bedrock investigation failed response validation (%s); "
                "retrying once after a short delay.",
                type(error).__name__,
            )
            time.sleep(2)
            continue
        except BedrockInvocationError as error:
            if not error.retryable or throttling_retry_used:
                raise
            throttling_retry_used = True
            LOGGER.warning(
                "Bedrock throttled an investigation request; retrying once after backoff."
            )
            time.sleep(5)
            continue

        if (
            not validation_retry_used
            and _DIAGNOSTIC_VALIDATION_GAP in result.assessment.missing_information
        ):
            validation_retry_used = True
            LOGGER.warning(
                "Bedrock assessment could not validate a diagnostic claim; "
                "retrying the investigation once after a short delay."
            )
            time.sleep(2)
            continue
        return result
    raise RuntimeError("Investigation retry loop ended unexpectedly.")


def _citation_labels(
    evidence_refs: list,
    knowledge_refs: list[int],
    result: InvestigationResult,
) -> str:
    labels = []
    for reference in evidence_refs:
        if 0 <= reference.evidence_index < len(result.evidence):
            item = result.evidence[reference.evidence_index]
            pointer = f" {reference.json_pointer}" if reference.json_pointer else ""
            labels.append(
                f"Evidence {reference.evidence_index + 1}: "
                f"{item.tool_name} ({item.resource.kind}/{item.resource.name}){pointer}"
            )
    for index in knowledge_refs:
        if 0 <= index < len(result.knowledge_sources):
            source = result.knowledge_sources[index]
            labels.append(f"Knowledge {index + 1}: {source.title} ({source.source})")
    return "; ".join(labels) if labels else "No references supplied."


def _render_items(title: str, items: list[str]) -> None:
    st.subheader(title)
    if not items:
        st.caption("No information available.")
        return
    for item in items:
        st.text(f"• {item}")


def _fallback_diagnostic_steps(
    result: InvestigationResult,
) -> list[tuple[str, str, list[str]]]:
    """Build bounded read-only checks when the analyst has no supported actions."""
    resource = result.affected_resource
    if resource is None:
        return []

    evidence_labels: dict[str, list[str]] = {}
    for index, evidence in enumerate(result.evidence, start=1):
        evidence_labels.setdefault(evidence.tool_name, []).append(
            f"Evidence {index}: {evidence.tool_name} ({evidence.status})"
        )

    gaps = [item.casefold() for item in result.assessment.missing_information]
    steps: list[tuple[str, str, list[str]]] = []
    if resource.kind == "Pod":
        pod_details = next(
            (item for item in result.evidence if item.tool_name == "get_pod_details"),
            None,
        )
        if pod_details is None or pod_details.status != "success":
            steps.append(
                (
                    "Inspect the pod's termination reason, exit code, restart count, "
                    "and probe configuration.",
                    f"kubectl describe pod {resource.name} -n {resource.namespace}",
                    evidence_labels.get("get_pod_details", []),
                )
            )
        logs = next(
            (
                item
                for item in result.evidence
                if item.tool_name == "get_container_logs"
            ),
            None,
        )
        if (
            any("previous" in gap or "container logs" in gap for gap in gaps)
            and (logs is None or logs.status != "success")
        ):
            steps.append(
                (
                    "Read logs from the previous container termination.",
                    "kubectl logs "
                    f"{resource.name} -n {resource.namespace} "
                    "--previous --all-containers=true --tail=100",
                    evidence_labels.get("get_container_logs", []),
                )
            )
        events = next(
            (
                item
                for item in result.evidence
                if item.tool_name == "get_pod_events"
            ),
            None,
        )
        if events is None or events.status != "success":
            steps.append(
                (
                    "Check recent events for this pod. If none are returned, verify "
                    "event availability and read access in the namespace.",
                    "kubectl get events "
                    f"-n {resource.namespace} "
                    f"--field-selector involvedObject.name={resource.name} "
                    "--sort-by=.lastTimestamp",
                    evidence_labels.get("get_pod_events", []),
                )
            )
    elif resource.kind == "Deployment":
        steps.extend(
            [
                (
                    "Inspect rollout conditions and replica counts.",
                    f"kubectl describe deployment {resource.name} "
                    f"-n {resource.namespace}",
                    evidence_labels.get("get_deployment_details", []),
                ),
                (
                    "Check recent events for this deployment.",
                    "kubectl get events "
                    f"-n {resource.namespace} "
                    f"--field-selector involvedObject.name={resource.name} "
                    "--sort-by=.lastTimestamp",
                    evidence_labels.get("get_pod_events", []),
                ),
            ]
        )
    return steps


def _render_investigation_sidebar(
    result: InvestigationResult,
    summary: InvestigationSummary | None,
) -> None:
    assessment = result.assessment
    _render_items(
        "Contradictions",
        [item.description for item in assessment.contradictions],
    )

    st.subheader("Evidence Collected")
    if not result.evidence:
        st.caption("No Kubernetes evidence was collected.")
    else:
        counts = {
            status: sum(item.status == status for item in result.evidence)
            for status in ("success", "insufficient", "error")
        }
        st.caption(
            f"{len(result.evidence)} evidence records: {counts['success']} successful, "
            f"{counts['insufficient']} insufficient, {counts['error']} failed."
        )
        if summary and summary.evidence:
            for finding in summary.evidence:
                st.text(f"• {finding.statement}")
                st.caption(_citation_labels(finding.evidence_refs, [], result))
        else:
            st.caption("No evidence summary is available; review the details below.")
        with st.expander("Evidence details"):
            for index, evidence in enumerate(result.evidence, start=1):
                st.text(
                    f"Evidence {index}: {evidence.tool_name} — "
                    f"{evidence.resource.kind}/{evidence.resource.name} "
                    f"({evidence.status})"
                )
                st.caption(
                    f"Namespace: {evidence.resource.namespace} | "
                    f"Source: {evidence.source} | "
                    f"Collected: {evidence.collected_at.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}"
                )
                st.json(evidence.evidence)
                if evidence.error:
                    error_messages = {
                        "NOT_FOUND": "The requested Kubernetes resource was not found.",
                        "AUTHENTICATION_FAILED": "Kubernetes authentication failed.",
                        "FORBIDDEN": "The read-only identity is not authorized for this request.",
                        "API_TIMEOUT": "The Kubernetes API request timed out.",
                        "API_UNAVAILABLE": "The Kubernetes API is unavailable.",
                    }
                    safe_message = error_messages.get(
                        evidence.error.code,
                        "The evidence tool could not complete this read request.",
                    )
                    st.warning(f"{evidence.error.code}: {safe_message}")

    st.subheader("Retrieved Troubleshooting Knowledge")
    if not result.knowledge_sources:
        st.caption("No relevant troubleshooting knowledge was retrieved.")
    else:
        if summary and summary.knowledge:
            for finding in summary.knowledge:
                st.text(f"• {finding.statement}")
                st.caption(_citation_labels([], finding.knowledge_refs, result))
        else:
            st.caption("No knowledge summary is available; review the details below.")
        with st.expander("Knowledge details"):
            for index, source in enumerate(result.knowledge_sources, start=1):
                st.text(f"Knowledge {index}: {source.title}")
                st.caption(f"Source: {source.source} | Section: {source.section or 'Unavailable'}")
                st.text(source.content[:2_000])


def _visible_evidence_gaps(result: InvestigationResult) -> list[str]:
    """Hide internal validation hints and summarize unavailable evidence."""
    internal_messages = (
        "Bedrock's diagnostic claim could not be validated",
        "Bedrock recommendations did not cite",
        "No supported probable cause identified",
    )
    gaps = []
    unavailable_tools = {
        item.tool_name for item in result.evidence if item.status != "success"
    }
    for item in result.assessment.missing_information:
        if any(marker in item for marker in internal_messages):
            continue
        if "Verify the relevant pod or deployment condition" in item:
            continue
        if "event" in item.casefold() and "get_pod_events" in unavailable_tools:
            continue
        if item not in gaps:
            gaps.append(item)
    for item in result.evidence:
        if item.status == "insufficient":
            gap = f"{item.tool_name} returned insufficient evidence."
        elif item.status == "error":
            gap = f"{item.tool_name} could not collect evidence."
        else:
            continue
        if gap not in gaps:
            gaps.append(gap)
    for error in result.execution.errors:
        if error not in gaps:
            gaps.append(error)
    return gaps[:3]


def render_report(
    result: InvestigationResult,
    incident_type: str,
    summary: InvestigationSummary | None = None,
    summary_error: str | None = None,
    *,
    left_column: DeltaGenerator | None = None,
    right_column: DeltaGenerator | None = None,
) -> None:
    if right_column is None:
        left_column, right_column = st.columns([1, 4])
    if left_column is not None:
        with left_column:
            _render_investigation_sidebar(result, summary)

    with right_column:
        _render_report_details(result, incident_type, summary, summary_error)


def _render_report_details(
    result: InvestigationResult,
    incident_type: str,
    summary: InvestigationSummary | None,
    summary_error: str | None,
) -> None:
    st.header("Investigation Report")
    resource = result.affected_resource
    if resource:
        st.markdown(
            f"**Affected resource:** {resource.kind}/{resource.name} "
            f"in {resource.namespace}"
        )
    else:
        st.markdown("**Affected resource:** Unavailable")
    st.caption(
        f"{incident_type} · Confidence: {result.assessment.confidence} · "
        f"{result.execution.completed_at.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}"
    )
    st.text(result.incident_summary)

    assessment = result.assessment
    st.subheader("Diagnostic Steps")
    if not assessment.recommendations:
        steps = _fallback_diagnostic_steps(result)
        if steps:
            st.caption(
                "No evidence-supported recommendations were returned. These "
                "read-only checks target the missing evidence; they are not a "
                "confirmed diagnosis or fix."
            )
            for action, command, sources in steps:
                st.text(f"• {action}")
                st.code(command, language="bash")
                if sources:
                    st.caption("Based on: " + "; ".join(sources))
        else:
            st.caption(
                "No supported recommendation or resource-specific diagnostic "
                "check is available. Confirm the affected resource and evidence "
                "before assigning a cause."
            )
    else:
        for recommendation in assessment.recommendations:
            st.text(f"• {recommendation.action}")
            st.caption(
                _citation_labels(
                    recommendation.evidence_refs,
                    recommendation.knowledge_refs,
                    result,
                )
            )

    st.subheader("Confirmed Facts")
    if not assessment.confirmed_facts:
        st.caption(
            "No successful live evidence supported a confirmed fact after "
            "validation; the incident description alone is not proof."
        )
    for finding in assessment.confirmed_facts:
        st.text(f"• {finding.statement}")
        st.caption(
            _citation_labels(finding.evidence_refs, finding.knowledge_refs, result)
        )

    st.subheader("Probable Root Causes")
    st.caption(f"Confidence: {assessment.confidence}")
    if not assessment.probable_causes:
        st.caption("No probable root cause was reported.")
    for finding in assessment.probable_causes:
        st.text(f"• {finding.statement}")
        st.caption(
            _citation_labels(finding.evidence_refs, finding.knowledge_refs, result)
        )

    _render_items("Missing Information", _visible_evidence_gaps(result))
    if summary_error:
        st.warning(summary_error)
    if summary and (
        len(result.assessment.confirmed_facts) > 10
        or len(result.knowledge_sources) > 10
        or any(len(source.content) > 800 for source in result.knowledge_sources[:10])
    ):
        st.caption(
            "The summaries use at most 10 confirmed facts and 10 knowledge "
            "passages, limited to 800 characters per passage. Review the details "
            "for additional material."
        )
    st.info(_REMINDER)


def render_operational_report(report: OperationalReport) -> None:
    summary = report.summary
    st.header("Infrastructure Status")
    st.caption(
        "Collected: "
        f"{report.collected_at.astimezone().strftime('%Y-%m-%d %H:%M:%S %Z')}"
    )
    if "overall_health" in summary:
        st.subheader("Overall Health")
        st.info(summary["overall_health"])

    pods = summary.get("pods", {})
    if "pods" in summary:
        st.subheader("Infrastructure Overview")
        overview_rows = [
            {"Metric": "Total pods", "Count": pods.get("total", 0)},
            *(
                {"Metric": f"Pods - {phase}", "Count": count}
                for phase, count in pods.get("by_phase", {}).items()
            ),
            {"Metric": "Not Ready", "Count": pods.get("not_ready", 0)},
            {
                "Metric": "Pods with restart activity",
                "Count": pods.get("with_restart_activity", 0),
            },
        ]
        st.table(overview_rows)
        st.subheader("Pod Status by Node")
        st.table(pods.get("by_node", []))
        if pods.get("issues"):
            st.subheader("Pods Requiring Attention")
            st.table(pods["issues"])

    deployments = summary.get("deployments", {})
    if "deployments" in summary:
        st.subheader("Deployment Status")
        st.table(
            [
                {
                    "Deployment": item.get("name"),
                    "Desired": item.get("desired"),
                    "Ready": item.get("ready"),
                    "Available": item.get("available"),
                    "Unavailable": item.get("unavailable"),
                }
                for item in deployments["rows"]
            ]
        )

    nodes = summary.get("nodes", {})
    if "nodes" in summary:
        st.subheader("Node Status")
        st.table(
            [
                {
                    "Node": item.get("name"),
                    "Ready": item.get("ready"),
                    "Memory Pressure": item.get("pressures", {}).get(
                        "MemoryPressure"
                    ),
                    "Disk Pressure": item.get("pressures", {}).get("DiskPressure"),
                    "PID Pressure": item.get("pressures", {}).get("PIDPressure"),
                    "Network Unavailable": item.get("pressures", {}).get(
                        "NetworkUnavailable"
                    ),
                }
                for item in nodes["rows"]
            ]
        )
        st.caption(
            "Capacity and allocatable values are not actual utilization. "
            "Metrics Server is not integrated."
        )

    warning_events = summary.get("warning_events", [])
    if warning_events:
        st.subheader("Warning Events")
        st.table(warning_events)
    if deployments.get("issues"):
        st.subheader("Deployments Requiring Attention")
        st.table(deployments["issues"])
    if nodes.get("issues"):
        st.subheader("Nodes Requiring Attention")
        st.table(nodes["issues"])

    errors = summary.get("collection_errors", [])
    if errors:
        st.subheader("Unavailable Data")
        for error in errors:
            if error.get("source") == "list_nodes" and error.get("code") == "FORBIDDEN":
                st.warning(
                    "Node information is unavailable because Kubernetes denied "
                    "the application's request to list cluster-scoped nodes. "
                    "Ask a cluster administrator to review the ServiceAccount's "
                    "read-only node permissions. Other collected data remains available."
                )
            else:
                st.warning(
                    f"{error.get('source')}: {error.get('code')} — "
                    f"{error.get('message')}"
                )
    st.caption(
        "Operational status is based on collected API evidence; it does not "
        "include CPU or memory utilization."
    )


def _set_results_sidebar_collapsed(collapsed: bool) -> None:
    st.session_state["results_sidebar_collapsed"] = collapsed


def _render_results_columns() -> tuple[
    DeltaGenerator | None, DeltaGenerator, DeltaGenerator
]:
    if "results_sidebar_collapsed" not in st.session_state:
        st.session_state["results_sidebar_collapsed"] = False

    if st.session_state["results_sidebar_collapsed"]:
        control = st.empty()
        return None, st.container(), control

    left_column, right_column = st.columns([1, 4])
    return left_column, right_column, left_column


def _friendly_error(error: Exception) -> str:
    if isinstance(error, KubernetesConfigurationError):
        return "Kubernetes access is unavailable. Check the read-only kubeconfig and cluster connectivity."
    if isinstance(error, KubernetesDiscoveryError):
        messages = {
            "AUTHENTICATION_FAILED": "Kubernetes authentication failed.",
            "FORBIDDEN": "The read-only identity cannot list resources in the approved namespace.",
            "API_TIMEOUT": "Kubernetes resource discovery timed out.",
            "API_UNAVAILABLE": "Kubernetes resource discovery is unavailable.",
        }
        return messages.get(
            error.code,
            "Kubernetes resources could not be discovered in the approved namespace.",
        )
    if isinstance(error, ResourceSelectionError):
        return str(error)
    if isinstance(error, BedrockConfigurationError):
        return "AWS Bedrock configuration or authentication failed. Check the configured region, model access, and credentials."
    if isinstance(error, InvalidBedrockResponseError):
        return f"Bedrock response failed validation: {error}"
    if isinstance(error, BedrockError):
        return "AWS Bedrock could not complete a valid investigation response. Please retry or review the application logs."
    if isinstance(error, ChromaError) or isinstance(error, (FileNotFoundError, OSError)):
        return "The ChromaDB knowledge base is unavailable. Check that the local index has been ingested and can be opened."
    if isinstance(error, ValueError):
        return str(error)
    return "The investigation could not be completed. Check application configuration and logs, then retry."


def _display_error(error: Exception) -> None:
    st.error(_friendly_error(error))


def _trace_assistant_response(response: AssistantResponse) -> None:
    result = response.investigation_result
    operational = response.operational_report
    trace_event(
        "application.request_completed",
        response_status=response.status,
        response_sha256=fingerprint(response.model_dump_json()),
        intent=response.intent_classification.intent,
        incident_type=(
            response.incident_preparation.classification.incident_type
            if response.incident_preparation
            else None
        ),
        resource_kind=(
            result.affected_resource.kind
            if result and result.affected_resource
            else None
        ),
        resource_name=(
            result.affected_resource.name
            if result and result.affected_resource
            else None
        ),
        investigation_iterations=result.execution.iterations if result else None,
        tool_call_count=len(result.execution.tool_calls) if result else None,
        evidence_count=len(result.evidence) if result else None,
        knowledge_count=len(result.knowledge_sources) if result else None,
        confidence=result.assessment.confidence if result else None,
        operational_sections=sorted(operational.summary) if operational else None,
        clarification_required=(
            response.incident_preparation.selected_resource is None
            if response.incident_preparation
            else False
        ),
    )


def _candidate_label(candidate) -> str:
    evidence = candidate.evidence
    if candidate.resource.kind == "Pod":
        restarts = sum(
            int(container.get("restart_count") or 0)
            for container in evidence.get("containers", [])
        )
        details = f"phase={evidence.get('phase') or 'unknown'}, restarts={restarts}"
    else:
        details = (
            f"ready={evidence.get('ready_replicas', 0)}/"
            f"{evidence.get('desired_replicas') or 0}"
        )
    return (
        f"{candidate.resource.kind}: {candidate.resource.name} "
        f"({details})"
    )


def _stored_preparation() -> IncidentPreparation | None:
    value = st.session_state.get("incident_preparation")
    return IncidentPreparation.model_validate(value) if value else None


def _run_selected_investigation(
    runtime: InvestigationRuntime,
    preparation: IncidentPreparation,
    resource: Resource,
) -> None:
    st.session_state["selected_resource"] = resource.model_dump(mode="json")
    st.session_state["investigation_status"] = "running"
    try:
        response = run_assistant(
            runtime.assistant_graph,
            description=preparation.incident_description,
            preparation=preparation,
            selected_resource=resource,
            intent_classification=IntentClassification.model_validate(
                st.session_state["intent_classification"]
            ),
        )
        _trace_assistant_response(response)
    except Exception:
        st.session_state["investigation_status"] = "failed"
        raise
    _store_assistant_response(response)
    st.session_state["investigation_status"] = "completed"


def _store_assistant_response(response: AssistantResponse) -> None:
    st.session_state["assistant_response"] = response.model_dump(mode="json")
    st.session_state["assistant_description"] = response.description
    st.session_state["intent_classification"] = (
        response.intent_classification.model_dump(mode="json")
    )
    if response.incident_preparation is not None:
        st.session_state["incident_preparation"] = (
            response.incident_preparation.model_dump(mode="json")
        )
    else:
        st.session_state.pop("incident_preparation", None)
    if response.investigation_result is not None:
        st.session_state["latest_investigation"] = (
            response.investigation_result.model_dump(mode="json")
        )
        st.session_state["latest_incident_type"] = (
            response.incident_preparation.classification.incident_type
            if response.incident_preparation is not None
            else "Unknown / Other"
        )
    elif response.status != "investigation":
        st.session_state.pop("latest_investigation", None)
    if response.operational_report is not None:
        st.session_state["latest_operational_report"] = (
            response.operational_report.model_dump(mode="json")
        )
    else:
        st.session_state.pop("latest_operational_report", None)


def _render_resource_clarification(
    runtime_factory: Callable[[], InvestigationRuntime],
) -> None:
    if (
        st.session_state.get("latest_investigation")
        or st.session_state.get("selected_resource")
    ):
        return
    preparation = _stored_preparation()
    if preparation is None:
        return

    st.subheader("Resource clarification required")
    if preparation.clarification_message:
        st.info(preparation.clarification_message)
    st.caption(
        f"Incident classification: {preparation.classification.incident_type} "
        f"({preparation.classification.incident_type_confidence} confidence). "
        "Your original description is retained."
    )
    candidates_by_id = {
        candidate.candidate_id: candidate
        for candidate in preparation.candidates
    }
    offered_ids = [
        candidate_id
        for candidate_id in preparation.suggested_candidate_ids
        if candidate_id in candidates_by_id
    ]
    with st.form("resource_clarification"):
        candidate_id = st.selectbox(
            "Discovered resources",
            options=["", *offered_ids],
            format_func=lambda value: (
                "Choose a discovered resource"
                if not value
                else _candidate_label(candidates_by_id[value])
            ),
        )
        resource_kind = st.selectbox("Manual resource type", options=["Pod", "Deployment"])
        resource_name = st.text_input("Manual resource name")
        submitted = st.form_submit_button("Continue investigation", type="primary")

    if not submitted:
        return
    request_id, trace_token = begin_request_trace(
        "resource_clarification",
        preparation.incident_description,
    )
    st.session_state["last_request_trace_id"] = request_id
    if not candidate_id and not resource_name.strip():
        trace_event(
            "application.request_failed",
            level=40,
            entrypoint="resource_clarification",
            failure_type="InputValidationError",
            failure_detail="No discovered resource or manual resource name was selected.",
        )
        end_request_trace(trace_token)
        st.error("Select a discovered resource or enter a resource name.")
        return

    try:
        runtime = runtime_factory()
        with st.status(
            "Verifying the selected resource and resuming investigation",
            state="running",
            expanded=True,
        ) as status:
            if candidate_id:
                resource = candidates_by_id[candidate_id].resource
            else:
                resource = Resource(
                    kind=resource_kind,
                    namespace=runtime.allowed_namespace,
                    name=resource_name.strip(),
                )
            st.session_state.pop("latest_investigation", None)
            _run_selected_investigation(runtime, preparation, resource)
            status.update(label="Investigation complete", state="complete", expanded=False)
    except Exception as error:
        st.session_state["investigation_status"] = (
            "awaiting_resource"
            if isinstance(error, ResourceSelectionError)
            else "failed"
        )
        LOGGER.error(
            "Clarified investigation failed (type=%s, detail=%s)",
            type(error).__name__,
            sanitize_for_prompt(str(error), max_chars=800),
        )
        trace_event(
            "application.request_failed",
            level=40,
            entrypoint="resource_clarification",
            failure_type=type(error).__name__,
            failure_detail=sanitize_for_prompt(str(error), max_chars=800),
        )
        _display_error(error)
    finally:
        end_request_trace(trace_token)


def _render_intent_clarification(
    runtime_factory: Callable[[], InvestigationRuntime],
) -> None:
    stored = st.session_state.get("assistant_response")
    if not stored:
        return
    response = AssistantResponse.model_validate(stored)
    if response.status != "unknown" or not response.clarification_question:
        return

    st.info(response.clarification_question)
    round_number = st.session_state.get("clarification_round", 0)
    with st.form(f"intent_clarification_{round_number}"):
        clarification = st.text_area(
            "Your clarification",
            key=f"intent_clarification_response_{round_number}",
            height=100,
        )
        submitted = st.form_submit_button("Submit Clarification", type="primary")

    if not submitted:
        return
    if not clarification.strip():
        st.error("Enter a clarification before submitting.")
        return

    original_request = st.session_state.get(
        "clarification_original_request", response.description
    )
    previous_request = st.session_state.get(
        "clarification_request", response.description
    )
    combined_request = (
        f"{previous_request}\n\nClarification: {clarification.strip()}"
    )
    request_id, trace_token = begin_request_trace(
        "intent_clarification",
        combined_request,
    )
    st.session_state["last_request_trace_id"] = request_id
    succeeded = False
    try:
        runtime = runtime_factory()
        st.session_state["investigation_status"] = "routing"
        result = run_assistant(
            runtime.assistant_graph,
            description=combined_request,
        )
        _trace_assistant_response(result)
        _store_assistant_response(result)
        st.session_state["clarification_original_request"] = original_request
        st.session_state["clarification_request"] = combined_request
        st.session_state["clarification_round"] = round_number + 1
        st.session_state["investigation_status"] = (
            "clarification_needed"
            if result.status == "unknown"
            else "awaiting_resource"
            if result.status == "clarification"
            else "completed"
        )
        succeeded = True
    except Exception as error:
        LOGGER.error(
            "Intent clarification failed (type=%s, detail=%s)",
            type(error).__name__,
            sanitize_for_prompt(str(error), max_chars=800),
        )
        trace_event(
            "application.request_failed",
            level=40,
            entrypoint="intent_clarification",
            failure_type=type(error).__name__,
            failure_detail=sanitize_for_prompt(str(error), max_chars=800),
        )
        st.session_state["investigation_status"] = "failed"
        _display_error(error)
    finally:
        end_request_trace(trace_token)

    if succeeded:
        st.rerun()


def main(
    *,
    runtime_factory: Callable[[], InvestigationRuntime] | None = None,
) -> None:
    st.set_page_config(layout="wide")
    left_column, right_column, control = _render_results_columns()
    with right_column:
        _render_main_content(runtime_factory, left_column, right_column, control)


def _render_main_content(
    runtime_factory: Callable[[], InvestigationRuntime] | None,
    left_column: DeltaGenerator | None,
    right_column: DeltaGenerator,
    control: DeltaGenerator,
) -> None:
    st.title("Agentic Infrastructure Incident Investigator")
    st.write(
        "Ask for live infrastructure status or describe an incident to investigate."
    )
    st.header("Infrastructure Request")

    with st.form("incident_form"):
        description = st.text_area(
            "Incident / Operations Description",
            key="incident_description_input",
            placeholder=(
                "Show all pods that are not running, or describe an incident "
                "you want investigated."
            ),
        )
        submitted = st.form_submit_button("Submit", type="primary")

    if submitted:
        request_id, trace_token = begin_request_trace(
            "streamlit_submit",
            description.strip(),
        )
        st.session_state["last_request_trace_id"] = request_id
        if not description.strip():
            trace_event(
                "application.request_failed",
                level=40,
                entrypoint="streamlit_submit",
                failure_type="InputValidationError",
                failure_detail="The submitted incident description was empty.",
            )
            end_request_trace(trace_token)
            st.error("Enter an infrastructure operations description.")
        else:
            try:
                with st.status(
                    "Classifying request and collecting live evidence",
                    state="running",
                    expanded=True,
                ) as status:
                    cached_value = st.session_state.get("assistant_response")
                    has_cached_result = bool(
                        st.session_state.get("latest_investigation")
                        or st.session_state.get("latest_operational_report")
                        or (
                            cached_value
                            and cached_value.get("status") == "unknown"
                        )
                    )
                    if (
                        cached_value
                        and cached_value.get("description") == description.strip()
                        and has_cached_result
                    ):
                        response = AssistantResponse.model_validate(cached_value)
                        status.update(
                            label="Showing the current request result",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        runtime = (runtime_factory or get_runtime)()
                        preparation = _stored_preparation()
                        if (
                            preparation is None
                            or preparation.incident_description != description.strip()
                        ):
                            for key in (
                                "assistant_response",
                                "intent_classification",
                                "incident_preparation",
                                "selected_resource",
                                "latest_investigation",
                                "latest_operational_report",
                                "clarification_original_request",
                                "clarification_request",
                                "clarification_round",
                            ):
                                st.session_state.pop(key, None)
                            preparation = None
                            intent_classification = None
                            selected_resource = None
                        else:
                            intent_value = st.session_state.get(
                                "intent_classification"
                            )
                            intent_classification = (
                                IntentClassification.model_validate(intent_value)
                                if intent_value
                                else None
                            )
                            selected_value = st.session_state.get("selected_resource")
                            selected_resource = (
                                Resource.model_validate(selected_value)
                                if selected_value
                                else None
                            )
                        st.session_state["investigation_status"] = "routing"
                        response = run_assistant(
                            runtime.assistant_graph,
                            description=description.strip(),
                            preparation=preparation,
                            selected_resource=selected_resource,
                            intent_classification=intent_classification,
                        )
                        _store_assistant_response(response)
                    if response.status == "unknown":
                        original_request = st.session_state.get(
                            "clarification_original_request"
                        )
                        if original_request != response.description:
                            st.session_state["clarification_original_request"] = (
                                response.description
                            )
                            st.session_state["clarification_request"] = (
                                response.description
                            )
                            st.session_state["clarification_round"] = 0
                    _trace_assistant_response(response)
                    if response.status == "clarification":
                        st.session_state["investigation_status"] = "awaiting_resource"
                        status.update(
                            label="Resource identification needs clarification",
                            state="complete",
                            expanded=False,
                        )
                    elif response.status == "unknown":
                        st.session_state["investigation_status"] = "clarification_needed"
                        status.update(
                            label="Request needs clarification",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        st.session_state["investigation_status"] = "completed"
                        status.update(
                            label=(
                                "Operational status ready"
                                if response.status == "operational"
                                else "Investigation complete"
                            ),
                            state="complete",
                            expanded=False,
                        )
            except Exception as error:
                status_message = sanitize_for_prompt(str(error), max_chars=800)
                LOGGER.error(
                    "Assistant request failed (type=%s, detail=%s)",
                    type(error).__name__,
                    status_message,
                )
                trace_event(
                    "application.request_failed",
                    level=40,
                    entrypoint="streamlit_submit",
                    failure_type=type(error).__name__,
                    failure_detail=status_message,
                )
                st.session_state["investigation_status"] = "failed"
                _display_error(error)
            finally:
                end_request_trace(trace_token)

    _render_resource_clarification(runtime_factory or get_runtime)
    _render_intent_clarification(runtime_factory or get_runtime)

    assistant_response = None
    operational_report = None
    stored_assistant = st.session_state.get("assistant_response")
    if stored_assistant:
        try:
            assistant_response = AssistantResponse.model_validate(stored_assistant)
            operational_report = assistant_response.operational_report
        except (TypeError, ValueError) as error:
            LOGGER.error(
                "Stored assistant response is invalid (type=%s)",
                type(error).__name__,
            )
            st.error("The saved assistant response could not be displayed. Submit again.")

    result = None
    stored_result = st.session_state.get("latest_investigation")
    if stored_result:
        try:
            result = InvestigationResult.model_validate(stored_result)
        except (TypeError, ValueError) as error:
            LOGGER.error("Stored investigation result is invalid (type=%s)", type(error).__name__)
            st.error("The saved investigation result could not be displayed. Run the investigation again.")
            result = None

    request_id = st.session_state.get("last_request_trace_id")
    if operational_report or result or request_id:
        collapsed = left_column is None
        control.button(
            ">" if collapsed else "<",
            key="expand_results_sidebar" if collapsed else "collapse_results_sidebar",
            help=(
                "Show investigation evidence and request details"
                if collapsed
                else "Hide investigation evidence and request details"
            ),
            on_click=_set_results_sidebar_collapsed,
            args=(not collapsed,),
        )
        with right_column:
            if operational_report:
                render_operational_report(operational_report)
        if result:
            render_report(
                result,
                st.session_state.get("latest_incident_type", "Unknown / Other"),
                summary=(
                    assistant_response.investigation_summary
                    if assistant_response
                    else None
                ),
                summary_error=(
                    assistant_response.summary_error if assistant_response else None
                ),
                left_column=left_column,
                right_column=right_column,
            )
        if request_id and left_column is not None:
            with left_column:
                st.caption(f"Request trace ID: `{request_id}`")


if __name__ == "__main__":
    main()
