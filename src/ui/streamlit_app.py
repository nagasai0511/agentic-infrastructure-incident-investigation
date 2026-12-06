"""Simple Streamlit interface for the existing incident investigation graph."""

import logging
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st
from chromadb.errors import ChromaError

from src.agent.application import build_bedrock_graph
from src.agent.bedrock import (
    BedrockConfigurationError,
    BedrockError,
    BedrockSettings,
    sanitize_for_prompt,
)
from src.agent.graph import investigate
from src.agent.state import InvestigationResult, Resource
from src.rag.agent_adapter import make_retriever
from src.rag.embeddings import BGEEmbedder
from src.rag.store import ChromaStore
from src.tools.kubernetes import (
    KubernetesConfigurationError,
    KubernetesSettings,
    build_kubernetes_tool_registry,
)
from src.tools.kubernetes.client import APPROVED_NAMESPACE

LOGGER = logging.getLogger(__name__)
RAG_DATABASE = PROJECT_ROOT / "src" / "rag" / "db"
INCIDENT_TYPES = (
    "CrashLoopBackOff",
    "ImagePullBackOff",
    "OOMKilled",
    "Pending Pod",
    "Deployment Failure",
    "Unknown / Other",
)
_POD_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
_REMINDER = (
    "These findings are AI-generated recommendations. Review the evidence and "
    "validate the suggested actions before making infrastructure changes."
)


@dataclass(frozen=True)
class InvestigationRuntime:
    graph: object
    allowed_namespace: str


@st.cache_resource(show_spinner=False)
def get_runtime() -> InvestigationRuntime:
    """Initialize reusable backend clients once per Streamlit process."""
    bedrock_settings = BedrockSettings.from_environment()
    kubernetes_settings = KubernetesSettings.from_environment()
    registry = build_kubernetes_tool_registry(settings=kubernetes_settings)
    store = ChromaStore(RAG_DATABASE, BGEEmbedder())
    graph = build_bedrock_graph(
        registry=registry,
        retriever=make_retriever(store),
        settings=bedrock_settings,
    )
    return InvestigationRuntime(
        graph=graph,
        allowed_namespace=registry.approved_namespace,
    )


def validate_inputs(
    *,
    namespace: str,
    pod_name: str,
    description: str,
    incident_type: str,
    allowed_namespace: str,
) -> str | None:
    """Validate form values before invoking any backend tools or models."""
    if namespace != allowed_namespace:
        return "Only the configured Kubernetes namespace is allowed."
    name = pod_name.strip()
    if (
        not name
        or len(name) > 253
        or not _POD_NAME.fullmatch(name)
        or any(
            len(part) > 63
            or not re.fullmatch(r"[a-z0-9](?:[-a-z0-9]*[a-z0-9])?", part)
            for part in name.split(".")
        )
    ):
        return "Enter a valid Kubernetes pod or deployment name."
    if not description.strip():
        return "Enter an incident description."
    if incident_type not in INCIDENT_TYPES:
        return "Select a valid incident type."
    return None


def run_investigation(
    runtime: InvestigationRuntime,
    *,
    namespace: str,
    pod_name: str,
    description: str,
    incident_type: str,
    investigator: Callable[..., InvestigationResult] = investigate,
) -> InvestigationResult:
    error = validate_inputs(
        namespace=namespace,
        pod_name=pod_name,
        description=description,
        incident_type=incident_type,
        allowed_namespace=runtime.allowed_namespace,
    )
    if error:
        raise ValueError(error)
    resource_kind = "Deployment" if incident_type == "Deployment Failure" else "Pod"
    resource = Resource(kind=resource_kind, namespace=namespace, name=pod_name.strip())
    incident_description = f"Incident type: {incident_type}\n{description.strip()}"
    return investigator(
        runtime.graph,
        incident_description=incident_description,
        affected_resource=resource,
    )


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


def render_report(result: InvestigationResult, incident_type: str) -> None:
    st.header("Investigation Report")
    st.subheader("Incident Summary")
    resource = result.affected_resource
    summary = {
        "Incident": result.incident_summary,
        "Namespace": resource.namespace if resource else "Unavailable",
        "Pod / resource name": resource.name if resource else "Unavailable",
        "Resource kind": resource.kind if resource else "Unavailable",
        "Incident type": incident_type,
        "Investigation timestamp": result.execution.completed_at.astimezone().strftime(
            "%Y-%m-%d %H:%M:%S %Z"
        ),
    }
    st.json(summary)

    assessment = result.assessment
    st.subheader("Confirmed Facts")
    if not assessment.confirmed_facts:
        st.caption("No confirmed facts were reported.")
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

    st.subheader("Evidence Collected")
    if not result.evidence:
        st.caption("No Kubernetes evidence was collected.")
    for index, evidence in enumerate(result.evidence, start=1):
        label = (
            f"Evidence {index}: {evidence.tool_name} — "
            f"{evidence.resource.kind}/{evidence.resource.name} "
            f"({evidence.status})"
        )
        with st.expander(label):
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
    for index, source in enumerate(result.knowledge_sources, start=1):
        with st.expander(f"Knowledge {index}: {source.title}"):
            st.caption(f"Source: {source.source} | Section: {source.section or 'Unavailable'}")
            st.text(source.content[:2_000])

    missing = list(assessment.missing_information)
    if result.execution.errors:
        missing.extend(result.execution.errors)
    _render_items("Missing Information", missing)
    _render_items(
        "Contradictions",
        [item.description for item in assessment.contradictions],
    )

    st.subheader("Recommended Actions")
    if not assessment.recommendations:
        st.caption("No recommendations were reported.")
    for recommendation in assessment.recommendations:
        st.text(f"• {recommendation.action}")
        st.caption(
            _citation_labels(
                recommendation.evidence_refs,
                recommendation.knowledge_refs,
                result,
            )
        )
    st.info(_REMINDER)


def _friendly_error(error: Exception) -> str:
    if isinstance(error, KubernetesConfigurationError):
        return "Kubernetes access is unavailable. Check the read-only kubeconfig and cluster connectivity."
    if isinstance(error, BedrockConfigurationError):
        return "AWS Bedrock configuration or authentication failed. Check the configured region, model access, and credentials."
    if isinstance(error, BedrockError):
        return "AWS Bedrock could not complete a valid investigation response. Please retry or review the application logs."
    if isinstance(error, ChromaError) or isinstance(error, (FileNotFoundError, OSError)):
        return "The ChromaDB knowledge base is unavailable. Check that the local index has been ingested and can be opened."
    if isinstance(error, ValueError):
        return str(error)
    return "The investigation could not be completed. Check application configuration and logs, then retry."


def _display_error(error: Exception) -> None:
    st.error(_friendly_error(error))


def main(
    *,
    runtime_factory: Callable[[], InvestigationRuntime] | None = None,
) -> None:
    st.title("Agentic Infrastructure Incident Investigator")
    st.write(
        "AI-assisted Kubernetes incident investigation using live infrastructure "
        "evidence and troubleshooting knowledge."
    )
    st.header("Incident Details")

    with st.form("incident_form"):
        namespace = st.selectbox(
            "Namespace",
            options=[APPROVED_NAMESPACE],
            index=0,
            help="The backend only permits its configured read-only namespace.",
        )
        incident_type = st.selectbox("Incident Type", options=INCIDENT_TYPES)
        resource_prompt = (
            "Pod name (enter the deployment name for Deployment Failure)"
            if incident_type == "Deployment Failure"
            else "Pod Name"
        )
        pod_name = st.text_input(resource_prompt)
        description = st.text_area(
            "Incident Description",
            placeholder=(
                "Frontend pod is repeatedly restarting and showing "
                "CrashLoopBackOff."
            ),
        )
        submitted = st.form_submit_button("Investigate", type="primary")

    if submitted:
        st.session_state.pop("latest_investigation", None)
        st.session_state.pop("latest_incident_type", None)
        validation_error = validate_inputs(
            namespace=namespace,
            pod_name=pod_name,
            description=description,
            incident_type=incident_type,
            allowed_namespace=APPROVED_NAMESPACE,
        )
        if validation_error:
            st.error(validation_error)
        else:
            try:
                with st.status(
                    "Investigation in progress",
                    state="running",
                    expanded=True,
                ) as status:
                    try:
                        st.write(
                            "The LangGraph workflow is planning evidence collection, "
                            "using registered read-only tools, retrieving ChromaDB "
                            "knowledge, and analyzing with AWS Bedrock. Individual "
                            "stage progress is not currently exposed by the backend."
                        )
                        runtime = (runtime_factory or get_runtime)()
                        if namespace != runtime.allowed_namespace:
                            raise ValueError(
                                "Only the configured Kubernetes namespace is allowed."
                            )
                        result = run_investigation(
                            runtime,
                            namespace=namespace,
                            pod_name=pod_name,
                            description=description,
                            incident_type=incident_type,
                        )
                        st.session_state["latest_investigation"] = result.model_dump(
                            mode="json"
                        )
                        st.session_state["latest_incident_type"] = incident_type
                        status.update(
                            label="Investigation complete",
                            state="complete",
                            expanded=False,
                        )
                    except Exception:
                        status.update(
                            label="Investigation failed",
                            state="error",
                            expanded=True,
                        )
                        raise
            except Exception as error:
                safe_diagnostic = sanitize_for_prompt(str(error), max_chars=800)
                LOGGER.error(
                    "Investigation failed (type=%s, detail=%s)",
                    type(error).__name__,
                    safe_diagnostic,
                )
                _display_error(error)

    stored_result = st.session_state.get("latest_investigation")
    if stored_result:
        try:
            result = InvestigationResult.model_validate(stored_result)
            render_report(
                result,
                st.session_state.get("latest_incident_type", "Unknown / Other"),
            )
        except (TypeError, ValueError) as error:
            LOGGER.error("Stored investigation result is invalid (type=%s)", type(error).__name__)
            st.error("The saved investigation result could not be displayed. Run the investigation again.")


if __name__ == "__main__":
    main()
