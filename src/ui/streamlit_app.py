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

from src.agent.application import build_bedrock_graph, build_bedrock_intake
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
    IncidentPreparation,
    InvestigationResult,
    Resource,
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


@st.cache_resource(show_spinner=False)
def get_runtime() -> InvestigationRuntime:
    """Initialize reusable backend clients once per Streamlit process."""
    bedrock_settings = BedrockSettings.from_environment()
    kubernetes_settings = KubernetesSettings.from_environment()
    registry = build_kubernetes_tool_registry(settings=kubernetes_settings)
    store = ChromaStore(RAG_DATABASE, BGEEmbedder())
    chat_model = create_chat_model(bedrock_settings)
    llm = BedrockLLM(chat_model)
    graph = build_bedrock_graph(
        registry=registry,
        retriever=make_retriever(store),
        settings=bedrock_settings,
        chat_model=chat_model,
    )
    intake = build_bedrock_intake(llm=llm, settings=kubernetes_settings)
    return InvestigationRuntime(
        graph=graph,
        intake=intake,
        allowed_namespace=registry.approved_namespace,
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
        result = run_investigation(
            runtime,
            preparation=preparation,
            resource=resource,
        )
    except Exception:
        st.session_state["investigation_status"] = "failed"
        raise
    st.session_state["latest_investigation"] = result.model_dump(mode="json")
    st.session_state["latest_incident_type"] = preparation.classification.incident_type
    st.session_state["investigation_status"] = "completed"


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
    if not candidate_id and not resource_name.strip():
        st.error("Select a discovered resource or enter a resource name.")
        return

    try:
        runtime = runtime_factory()
        with st.status(
            "Verifying the selected resource and resuming investigation",
            state="running",
            expanded=True,
        ) as status:
            resource = runtime.intake.verify_selection(
                preparation,
                candidate_id=candidate_id or None,
                resource_kind=resource_kind if not candidate_id else None,
                resource_name=resource_name.strip() if not candidate_id else None,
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
        _display_error(error)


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
        description = st.text_area(
            "Incident Description",
            key="incident_description_input",
            placeholder=(
                "The frontend application is unavailable. Its pod keeps restarting, "
                "and users cannot access the application."
            ),
        )
        submitted = st.form_submit_button("Investigate", type="primary")

    if submitted:
        if not description.strip():
            st.error("Enter an incident description.")
        else:
            try:
                with st.status(
                    "Classifying incident and identifying affected resources",
                    state="running",
                    expanded=True,
                ) as status:
                    runtime = (runtime_factory or get_runtime)()
                    existing = _stored_preparation()
                    if (
                        existing is not None
                        and existing.incident_description == description.strip()
                    ):
                        preparation = existing
                    else:
                        st.session_state["investigation_status"] = "classifying"
                        preparation = runtime.intake.prepare(description.strip())
                        st.session_state.pop("latest_investigation", None)
                        st.session_state.pop("selected_resource", None)
                        st.session_state["incident_preparation"] = (
                            preparation.model_dump(mode="json")
                        )

                    selected_value = st.session_state.get("selected_resource")
                    if preparation.selected_resource is not None:
                        candidate_id = next(
                            candidate.candidate_id
                            for candidate in preparation.candidates
                            if candidate.resource == preparation.selected_resource
                        )
                        resource = runtime.intake.verify_selection(
                            preparation,
                            candidate_id=candidate_id,
                        )
                    elif selected_value:
                        resource = Resource.model_validate(selected_value)
                        resource = runtime.intake.verify_selection(
                            preparation,
                            candidate_id=next(
                                (
                                    candidate.candidate_id
                                    for candidate in preparation.candidates
                                    if candidate.resource == resource
                                ),
                                None,
                            ),
                            resource_kind=resource.kind,
                            resource_name=resource.name,
                        )
                    else:
                        st.session_state["investigation_status"] = "awaiting_resource"
                        status.update(
                            label="Resource identification requires clarification",
                            state="complete",
                            expanded=False,
                        )
                        resource = None

                    if resource is not None:
                        st.session_state.pop("latest_investigation", None)
                        _run_selected_investigation(runtime, preparation, resource)
                        status.update(
                            label="Investigation complete",
                            state="complete",
                            expanded=False,
                        )
            except Exception as error:
                status_message = sanitize_for_prompt(str(error), max_chars=800)
                LOGGER.error(
                    "Incident intake or investigation failed (type=%s, detail=%s)",
                    type(error).__name__,
                    status_message,
                )
                st.session_state["investigation_status"] = "failed"
                _display_error(error)

    _render_resource_clarification(runtime_factory or get_runtime)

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
