"""Simple Streamlit interface for the existing incident investigation graph."""

import logging
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from html import escape
from pathlib import Path
from typing import Callable, Literal

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from chromadb.errors import ChromaError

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
    EvidenceResponse,
    EvidenceReference,
    Finding,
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
from src.integrations.jira_client import (
    JiraCloudClient,
    JiraConfigurationError,
    JiraRequestError,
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
from src.ui.theme import (
    CONNECTION_ICON_HTML,
    DASHBOARD_CSS,
    HEADER_ICON_HTML,
    SIDEBAR_CLOCK_ICON_HTML,
    SIDEBAR_BRAND_HTML,
)

LOGGER = logging.getLogger(__name__)
RAG_DATABASE = PROJECT_ROOT / "src" / "rag" / "db"
_NO_MATCHING_RESOURCE = "__none_of_these__"
_REMINDER = (
    "These findings are AI-generated recommendations. Review the evidence and "
    "validate the suggested actions before making infrastructure changes."
)
_REQUEST_STATE_KEYS = (
    "assistant_response",
    "intent_classification",
    "incident_preparation",
    "selected_resource",
    "latest_investigation",
    "latest_operational_report",
    "clarification_original_request",
    "clarification_request",
    "clarification_round",
)
_JIRA_STATE_KEYS = (
    "request_signature",
    "jira_issue_context",
    "jira_prompt_context",
)
_MAX_RECENT_ACTIVITY = 5
_NO_REFERENCES = "No references supplied."
_EVIDENCE_LABELS = {
    "get_pod_details": ("Pod Details", "deployed_code"),
    "get_container_logs": ("Container Logs", "list_alt"),
    "get_pod_events": ("Pod Events", "stars"),
    "get_deployment_details": ("Deployment Details", "rocket_launch"),
}
_CONNECTION_STATES = {
    "connected": "Connected to Kubernetes",
    "unavailable": "Kubernetes unavailable",
    "unknown": "Kubernetes not checked yet",
}
_KUBERNETES_UNAVAILABLE_CODES = {
    "API_UNAVAILABLE",
    "API_TIMEOUT",
    "AUTHENTICATION_FAILED",
}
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


@st.cache_resource(show_spinner=False)
def _get_jira_client() -> JiraCloudClient:
    return JiraCloudClient.from_environment()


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
    return "; ".join(labels) if labels else _NO_REFERENCES


def _render_bullets(items: list[str], empty_message: str) -> None:
    if not items:
        st.caption(empty_message)
        return
    for item in items:
        st.text(f"• {item}")


def _card_title(icon: str, color: str, title: str) -> None:
    st.subheader(f":{color}[:material/{icon}:] {title}")


def _render_findings(
    findings: list[Finding],
    empty_message: str,
) -> None:
    if not findings:
        st.caption(empty_message)
    for finding in findings:
        st.text(f"• {finding.statement}")


def _report_statements(
    result: InvestigationResult,
) -> list[tuple[str, str, list[EvidenceReference], list[int]]]:
    statements = [
        ("Root Cause", item.statement, item.evidence_refs, item.knowledge_refs)
        for item in result.assessment.probable_causes
    ]
    statements.extend(
        ("Confirmed Fact", item.statement, item.evidence_refs, item.knowledge_refs)
        for item in result.assessment.confirmed_facts
    )
    statements.extend(
        ("Recommendation", item.action, item.evidence_refs, item.knowledge_refs)
        for item in result.assessment.recommendations
    )
    statements.extend(
        ("Contradiction", item.description, item.evidence_refs, [])
        for item in result.assessment.contradictions
    )
    return statements


def _render_statement_sources(
    result: InvestigationResult,
    source_kind: Literal["evidence", "knowledge"],
) -> None:
    statements: list[tuple[str, str, str]] = []
    for label, statement, evidence_refs, knowledge_refs in _report_statements(result):
        citations = (
            _citation_labels(evidence_refs, [], result)
            if source_kind == "evidence"
            else _citation_labels([], knowledge_refs, result)
        )
        if citations != _NO_REFERENCES:
            statements.append((label, statement, citations))
    if statements:
        st.markdown("**Sources cited by the report**")
        for label, statement, citations in statements:
            st.text(f"{label}: {statement}")
            st.caption(citations)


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


def _evidence_error_message(evidence: EvidenceResponse) -> str:
    error_messages = {
        "NOT_FOUND": "The requested Kubernetes resource was not found.",
        "AUTHENTICATION_FAILED": "Kubernetes authentication failed.",
        "FORBIDDEN": "The read-only identity is not authorized for this request.",
        "API_TIMEOUT": "The Kubernetes API request timed out.",
        "API_UNAVAILABLE": "The Kubernetes API is unavailable.",
    }
    code = evidence.error.code if evidence.error else "UNKNOWN"
    safe_message = error_messages.get(
        code,
        "The evidence tool could not complete this read request.",
    )
    return f"{code}: {safe_message}"


def _render_evidence_details(
    result: InvestigationResult,
    summary: InvestigationSummary | None,
) -> None:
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
        _render_statement_sources(result, "evidence")
        if summary and summary.evidence:
            for finding in summary.evidence:
                st.text(f"Evidence Summary: {finding.statement}")
                citations = _citation_labels(finding.evidence_refs, [], result)
                if citations != _NO_REFERENCES:
                    st.caption(citations)
        else:
            st.caption("No evidence summary is available; review the details below.")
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
                st.warning(_evidence_error_message(evidence))


def _render_knowledge_details(
    result: InvestigationResult,
    summary: InvestigationSummary | None,
) -> None:
    if not result.knowledge_sources:
        st.caption("No relevant troubleshooting knowledge was retrieved.")
        return
    _render_statement_sources(result, "knowledge")
    if summary and summary.knowledge:
        for finding in summary.knowledge:
            st.text(f"Knowledge Summary: {finding.statement}")
            citations = _citation_labels([], finding.knowledge_refs, result)
            if citations != _NO_REFERENCES:
                st.caption(citations)
    else:
        st.caption("No knowledge summary is available; review the details below.")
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


def _restart_count(result: InvestigationResult) -> int | None:
    """Sum container restarts from successful pod evidence, if any was collected."""
    pod_details = next(
        (
            item
            for item in result.evidence
            if item.tool_name == "get_pod_details" and item.status == "success"
        ),
        None,
    )
    containers = pod_details.evidence.get("containers") if pod_details else None
    if not isinstance(containers, list):
        return None
    total = 0
    for container in containers:
        count = container.get("restart_count") if isinstance(container, dict) else None
        if isinstance(count, int) and not isinstance(count, bool):
            total += count
    return total


def _replica_status(result: InvestigationResult) -> str:
    deployment = next(
        (
            item
            for item in result.evidence
            if item.tool_name == "get_deployment_details" and item.status == "success"
        ),
        None,
    )
    if deployment is None:
        return "Unavailable"
    ready = deployment.evidence.get("ready_replicas")
    desired = deployment.evidence.get("desired_replicas")
    if not isinstance(ready, int) or not isinstance(desired, int):
        return "Unavailable"
    return f"{ready}/{desired} ready"


def _incident_summary_rows(
    result: InvestigationResult,
    incident_type: str,
) -> list[tuple[str, str]]:
    resource = result.affected_resource
    rows = [
        (
            "Resource",
            f"{resource.kind}/{resource.name}" if resource else "Unavailable",
        ),
        ("Namespace", resource.namespace if resource else "Unavailable"),
        ("Issue", incident_type),
    ]
    if resource and resource.kind == "Deployment":
        rows.append(("Replicas", _replica_status(result)))
    else:
        restarts = _restart_count(result)
        rows.append(
            ("Restarts", str(restarts) if restarts is not None else "Unavailable")
        )
    return rows


def _render_key_values(rows: list[tuple[str, str]]) -> None:
    body = "".join(
        f"<tr><th>{escape(key)}</th><td>{escape(value)}</td></tr>"
        for key, value in rows
    )
    st.markdown(f'<table class="kv">{body}</table>', unsafe_allow_html=True)


def _render_completion_banner(confidence: str) -> None:
    with st.container(border=True, key="banner_complete"):
        status_column, confidence_column = st.columns(
            [2, 1], vertical_alignment="center"
        )
        status_column.markdown(":green[:material/check_circle: **Investigation Complete**]")
        confidence_column.markdown(
            '<div class="banner-confidence">Confidence: '
            f'<span class="pill pill-{escape(confidence)}">'
            f"{escape(confidence.capitalize())}</span></div>",
            unsafe_allow_html=True,
        )


def _render_recommendations(result: InvestigationResult) -> None:
    recommendations = result.assessment.recommendations
    if recommendations:
        for recommendation in recommendations:
            st.text(f"• {recommendation.action}")
        return
    st.caption(
        "No evidence-supported recommendation was returned. Review the "
        "affected resource and available evidence before choosing a fix."
    )
    steps = _fallback_diagnostic_steps(result)
    if steps:
        st.markdown("**Diagnostic Steps**")
        st.caption(
            "These read-only checks target missing evidence; they are "
            "not a confirmed diagnosis or fix."
        )
        for action, command, sources in steps:
            st.text(f"• {action}")
            st.code(command, language="bash")
            if sources:
                st.caption("Based on: " + "; ".join(sources))


def render_report(
    result: InvestigationResult,
    incident_type: str,
    summary: InvestigationSummary | None = None,
    summary_error: str | None = None,
) -> None:
    assessment = result.assessment
    _render_completion_banner(assessment.confidence)
    if summary_error:
        st.warning(summary_error)

    if assessment.contradictions:
        with st.container(border=True, key="card_contradictions"):
            _card_title("compare_arrows", "orange", "Contradictions")
            for contradiction in assessment.contradictions:
                st.text(f"• {contradiction.description}")

    summary_column, cause_column = st.columns(2)
    with summary_column:
        with st.container(border=True, key="card_summary"):
            st.header(":blue[:material/description:] Investigation Report")
            _card_title("warning", "red", "Incident Summary")
            _render_key_values(_incident_summary_rows(result, incident_type))
    with cause_column:
        with st.container(border=True, key="card_root_cause"):
            st.markdown('<div class="header-spacer"></div>', unsafe_allow_html=True)
            _card_title("lightbulb", "orange", "Root Cause")
            _render_findings(
                assessment.probable_causes,
                "No probable root cause was reported.",
            )

    facts_column, recommendations_column = st.columns(2)
    with facts_column:
        with st.container(border=True, key="card_facts"):
            _card_title("check_circle", "green", "Confirmed Facts")
            _render_findings(
                assessment.confirmed_facts,
                "No successful live evidence supported a confirmed fact after "
                "validation; the incident description alone is not proof.",
            )
    with recommendations_column:
        with st.container(border=True, key="card_recommendations"):
            _card_title("info", "blue", "Recommendations")
            _render_recommendations(result)

    with st.container(border=True, key="card_missing"):
        _card_title("help", "violet", "Missing Information")
        _render_bullets(
            _visible_evidence_gaps(result),
            "No additional information available.",
        )

    completed = result.execution.completed_at.astimezone().strftime(
        "%Y-%m-%d %H:%M:%S %Z"
    )
    with st.expander(
        f":material/description: Evidence Details ({len(result.evidence)})"
    ):
        st.caption(f"Investigation completed: {completed}")
        _render_evidence_details(result, summary)
    with st.expander(
        f":material/menu_book: Knowledge References ({len(result.knowledge_sources)})"
    ):
        _render_knowledge_details(result, summary)

    if summary and (
        len(assessment.confirmed_facts) > 10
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


def _kubernetes_connection_state(
    evidence: list[EvidenceResponse],
    current: str,
) -> str:
    """Derive connectivity only from live evidence that was actually collected."""
    if any(item.status == "success" for item in evidence):
        return "connected"
    if any(
        item.error and item.error.code in _KUBERNETES_UNAVAILABLE_CODES
        for item in evidence
    ):
        return "unavailable"
    return current


def _relative_time(moment: datetime, now: datetime | None = None) -> str:
    seconds = max(0, int(((now or datetime.now(timezone.utc)) - moment).total_seconds()))
    if seconds < 60:
        return "just now"
    if seconds < 3600:
        return f"{seconds // 60} min ago"
    if seconds < 86400:
        return f"{seconds // 3600} h ago"
    return f"{seconds // 86400} d ago"


def _record_activity(response: AssistantResponse) -> None:
    """Keep a short, session-only history of completed requests."""
    result = response.investigation_result
    report = response.operational_report
    if response.status == "investigation" and result is not None:
        label = (
            response.incident_preparation.classification.incident_type
            if response.incident_preparation is not None
            else "Unknown / Other"
        )
        kind, completed_at = "incident", result.execution.completed_at
    elif response.status == "operational" and report is not None:
        label, kind, completed_at = "Infrastructure Status", "operational", report.collected_at
    else:
        return
    entries = st.session_state.get("recent_activity", [])
    entries.insert(
        0,
        {"label": label, "kind": kind, "completed_at": completed_at.isoformat()},
    )
    st.session_state["recent_activity"] = entries[:_MAX_RECENT_ACTIVITY]


def _start_new_investigation() -> None:
    for key in (
        *_REQUEST_STATE_KEYS,
        *_JIRA_STATE_KEYS,
        "last_request_trace_id",
        "investigation_status",
    ):
        st.session_state.pop(key, None)
    st.session_state["incident_description_input"] = ""
    st.session_state["jira_issue_key_input"] = ""


def _render_connection_status() -> None:
    state = st.session_state.get("kubernetes_status", "unknown")
    if state not in _CONNECTION_STATES:
        state = "unknown"
    st.markdown(
        '<div class="connection-status">'
        f'<span class="dot dot-{state}"></span>'
        f"<span>{_CONNECTION_STATES[state]}</span>"
        f"{CONNECTION_ICON_HTML}</div>",
        unsafe_allow_html=True,
    )


def _render_recent_activity() -> None:
    st.markdown(
        '<div class="sidebar-heading">'
        f"{SIDEBAR_CLOCK_ICON_HTML}Recent Activity</div>",
        unsafe_allow_html=True,
    )
    entries = st.session_state.get("recent_activity", [])
    if not entries:
        st.caption("No investigations in this session yet.")
        return
    now = datetime.now(timezone.utc)
    st.markdown(
        "".join(
            '<div class="activity-item">'
            f'<span class="dot dot-{escape(entry["kind"])}"></span>'
            "<div>"
            f'<div class="activity-label">{escape(entry["label"])}</div>'
            '<div class="activity-time">'
            f'{escape(_relative_time(datetime.fromisoformat(entry["completed_at"]), now))}'
            "</div></div></div>"
            for entry in entries
        ),
        unsafe_allow_html=True,
    )


def _evidence_label(tool_name: str) -> tuple[str, str]:
    if tool_name in _EVIDENCE_LABELS:
        return _EVIDENCE_LABELS[tool_name]
    words = "".join(
        character if character.isalnum() else " " for character in tool_name
    )
    return words.title().strip() or "Evidence", "description"


def _render_evidence_overview(
    evidence: list[EvidenceResponse],
    resource: Resource | None,
) -> None:
    with st.expander("Evidence Collected", expanded=True):
        if not evidence:
            st.caption("No evidence collected yet.")
        else:
            successful = sum(item.status == "success" for item in evidence)
            tone = (
                "all"
                if successful == len(evidence)
                else "none"
                if successful == 0
                else "partial"
            )
            st.markdown(
                f'<div class="evidence-ratio evidence-ratio-{tone}">'
                f"{successful} / {len(evidence)} successful</div>",
                unsafe_allow_html=True,
            )
            for item in evidence:
                label, icon = _evidence_label(item.tool_name)
                suffix = "" if item.status == "success" else f" ({item.status})"
                st.markdown(f":material/{icon}: {label}{suffix}")
        if resource:
            st.markdown(":material/description: Resource Info")


def render_sidebar(
    evidence: list[EvidenceResponse],
    request_id: str | None,
    resource: Resource | None = None,
) -> None:
    with st.sidebar:
        st.markdown(SIDEBAR_BRAND_HTML, unsafe_allow_html=True)
        st.button(
            "New Investigation",
            key="new_investigation",
            icon=":material/play_arrow:",
            type="primary",
            on_click=_start_new_investigation,
        )
        _render_recent_activity()
        _render_evidence_overview(evidence, resource)
        if request_id:
            st.caption(f"Request trace ID: `{request_id}`")


def _friendly_error(error: Exception) -> str:
    if isinstance(error, JiraConfigurationError):
        return (
            "Jira access is not configured. Set JIRA_BASE_URL, JIRA_EMAIL, and "
            "JIRA_API_TOKEN in the protected application environment."
        )
    if isinstance(error, JiraRequestError):
        return str(error)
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
    if isinstance(error, (KubernetesConfigurationError, KubernetesDiscoveryError)):
        st.session_state["kubernetes_status"] = "unavailable"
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
        reasons = [
            container.get("waiting_reason") or container.get("termination_reason")
            for container in evidence.get("containers", [])
            if container.get("waiting_reason") or container.get("termination_reason")
        ]
        reasons.extend(
            condition.get("reason")
            for condition in evidence.get("conditions", [])
            if condition.get("status") == "False" and condition.get("reason")
        )
        reasons.extend(
            event.get("reason")
            for event in evidence.get("events", [])
            if event.get("reason")
        )
        reasons = list(dict.fromkeys(reasons))
        details = f"phase={evidence.get('phase') or 'unknown'}, restarts={restarts}"
        if reasons:
            details += f", signals={', '.join(reasons[:3])}"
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
    _record_activity(response)
    collected = (
        response.investigation_result.evidence
        if response.investigation_result is not None
        else response.operational_report.evidence
        if response.operational_report is not None
        else []
    )
    st.session_state["kubernetes_status"] = _kubernetes_connection_state(
        collected, st.session_state.get("kubernetes_status", "unknown")
    )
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
            options=["", *offered_ids, _NO_MATCHING_RESOURCE],
            format_func=lambda value: (
                "Choose a matching resource"
                if not value
                else "None of these — enter resource name"
                if value == _NO_MATCHING_RESOURCE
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
    selected_candidate_id = (
        None if candidate_id in {"", _NO_MATCHING_RESOURCE} else candidate_id
    )
    if not selected_candidate_id and not resource_name.strip():
        trace_event(
            "application.request_failed",
            level=40,
            entrypoint="resource_clarification",
            failure_type="InputValidationError",
            failure_detail="No suggested or manual resource was selected.",
        )
        end_request_trace(trace_token)
        st.error(
            "Select a matching resource, or choose 'None of these' and enter "
            "a resource name."
        )
        return

    try:
        runtime = runtime_factory()
        with st.status(
            "Verifying the selected resource and resuming investigation",
            state="running",
            expanded=True,
        ) as status:
            if selected_candidate_id:
                resource = candidates_by_id[selected_candidate_id].resource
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
    st.set_page_config(
        page_title="Incident Investigation",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    st.markdown(DASHBOARD_CSS, unsafe_allow_html=True)
    _render_main_content(runtime_factory)


def _render_header() -> None:
    icon_column, title_column = st.columns([3, 28], vertical_alignment="center")
    icon_column.markdown(HEADER_ICON_HTML, unsafe_allow_html=True)
    with title_column:
        st.title("Incident Investigation")
        st.caption(
            "Ask for live infrastructure status or describe an incident to investigate."
        )


def _render_jira_issue_context() -> None:
    context = st.session_state.get("jira_issue_context")
    if not isinstance(context, dict):
        return
    with st.expander("Jira issue context", expanded=False):
        st.caption(f"Issue: {context.get('issue_key', 'Unknown')}")
        st.text("Summary")
        st.text(context.get("summary") or "(No summary provided.)")
        st.text("Description")
        st.text(context.get("description") or "(No description provided.)")
        attachments = context.get("attachments", [])
        if attachments:
            st.text("Text attachments")
            for attachment in attachments:
                if isinstance(attachment, dict):
                    st.text(
                        f"{attachment.get('status', 'Skipped')}: "
                        f"{attachment.get('filename', 'unnamed attachment')}"
                    )


def _render_main_content(
    runtime_factory: Callable[[], InvestigationRuntime] | None,
) -> None:
    # Filled at the end of the run so it reflects this request's evidence.
    connection_slot = st.empty()
    _render_header()

    input_mode = st.radio(
        "Request source",
        ("Incident description", "Jira issue key"),
        horizontal=True,
        key="request_input_mode",
    )
    with st.form("incident_form"):
        input_column, submit_column = st.columns([5, 1], vertical_alignment="center")
        with input_column:
            if input_mode == "Incident description":
                description = st.text_area(
                    "Incident / Operations Description",
                    key="incident_description_input",
                    label_visibility="collapsed",
                    height=90,
                    placeholder=(
                        "Show all pods that are not running, or describe an incident "
                        "you want investigated."
                    ),
                )
            else:
                description = st.text_input(
                    "Jira Service Management issue key",
                    key="jira_issue_key_input",
                    label_visibility="collapsed",
                    placeholder="SUP-1",
                )
        with submit_column:
            submitted = st.form_submit_button(
                "Submit",
                type="primary",
                icon=":material/send:",
            )

    if submitted:
        request_value = description.strip()
        request_id, trace_token = begin_request_trace(
            "streamlit_submit",
            request_value,
        )
        st.session_state["last_request_trace_id"] = request_id
        if not request_value:
            failure_detail = (
                "The submitted Jira issue key was empty."
                if input_mode == "Jira issue key"
                else "The submitted incident description was empty."
            )
            trace_event(
                "application.request_failed",
                level=40,
                entrypoint="streamlit_submit",
                failure_type="InputValidationError",
                failure_detail=failure_detail,
            )
            end_request_trace(trace_token)
            st.error(
                "Enter a Jira issue key such as SUP-1."
                if input_mode == "Jira issue key"
                else "Enter an infrastructure operations description."
            )
        else:
            try:
                with st.status(
                    "Classifying request and collecting live evidence",
                    state="running",
                    expanded=True,
                ) as status:
                    request_signature = f"{input_mode}:{request_value}"
                    same_request = (
                        st.session_state.get("request_signature")
                        == request_signature
                    )
                    if not same_request:
                        for key in (*_REQUEST_STATE_KEYS, *_JIRA_STATE_KEYS):
                            st.session_state.pop(key, None)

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
                        and same_request
                        and has_cached_result
                    ):
                        response = AssistantResponse.model_validate(cached_value)
                        status.update(
                            label="Showing the current request result",
                            state="complete",
                            expanded=False,
                        )
                    else:
                        if input_mode == "Jira issue key":
                            investigation_description = st.session_state.get(
                                "jira_prompt_context"
                            )
                            if not isinstance(investigation_description, str):
                                jira_issue = _get_jira_client().get_issue(request_value)
                                investigation_description = (
                                    jira_issue.to_investigation_description()
                                )
                                st.session_state["jira_issue_context"] = (
                                    jira_issue.to_display_data()
                                )
                                st.session_state["jira_prompt_context"] = (
                                    investigation_description
                                )
                            st.session_state["request_signature"] = request_signature
                        else:
                            investigation_description = request_value
                            st.session_state["request_signature"] = request_signature

                        runtime = (runtime_factory or get_runtime)()
                        preparation = _stored_preparation()
                        if (
                            preparation is None
                            or preparation.incident_description
                            != investigation_description
                        ):
                            for key in _REQUEST_STATE_KEYS:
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
                            description=investigation_description,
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

    _render_jira_issue_context()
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
        )

    with connection_slot.container():
        _render_connection_status()
    render_sidebar(
        result.evidence
        if result
        else operational_report.evidence
        if operational_report
        else [],
        request_id,
        result.affected_resource if result else None,
    )


if __name__ == "__main__":
    main()
