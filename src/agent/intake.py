"""Structured incident classification and resource selection for intake."""

from __future__ import annotations

import json
from difflib import SequenceMatcher
import re
import time
from collections.abc import Callable, Sequence

from pydantic import BaseModel, ConfigDict, ValidationError

from .bedrock import (
    BedrockInputSizeError,
    BedrockLLM,
    InvalidBedrockResponseError,
    sanitize_for_prompt,
)
from .prompts import INCIDENT_CLASSIFICATION_PROMPT, RESOURCE_SELECTION_PROMPT
from .state import (
    Confidence,
    IncidentType,
    IncidentClassification,
    IncidentPreparation,
    Resource,
    ResourceCandidate,
    ResourceKind,
    ResourceSelection,
    EvidenceResponse,
)
from .tracing import fingerprint, operation_scope, trace_event

_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
_LABEL = re.compile(r"^[a-z0-9](?:[-a-z0-9]*[a-z0-9])?$")
_MAX_CANDIDATES_FOR_MODEL = 40
_MAX_CLARIFICATION_CANDIDATES = 5
_MAX_SELECTION_PAYLOAD_CHARS = 20_000
_OVERSIZED_INVENTORY = "Resource inventory is too large for model selection."
_RESOURCE_STOP_WORDS = {
    "a", "an", "and", "are", "as", "at", "be", "by", "check", "cluster",
    "container", "containers", "deployment", "deployments", "describe",
    "determine", "does", "for", "from",
    "has", "in", "incident", "investigate", "is", "it", "its", "kubernetes",
    "namespace", "of", "on", "or", "pod", "pods", "please", "report", "resource",
    "service", "show",
    "status", "the", "this", "to", "with", "workload",
}


class ClassificationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    incident_type: IncidentType
    incident_type_confidence: Confidence
    resource_kind: ResourceKind
    resource_name: str | None
    resource_confidence: Confidence
    rationale: str


class SelectionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    selected_candidate_id: str | None
    candidate_ids: list[str]
    confidence: Confidence
    incident_type: IncidentType
    incident_type_confidence: Confidence
    rationale: str


class ResourceSelectionError(ValueError):
    """The selected resource is invalid, unauthorized, or no longer exists."""


class ResourceNotFoundError(ResourceSelectionError):
    """A resource name could not be found in the approved namespace."""


class BedrockIncidentIntake:
    """Classify a user description and resolve a verified cluster resource."""

    def __init__(
        self,
        llm: BedrockLLM,
        *,
        discoverer: Callable[[], Sequence[ResourceCandidate]],
        verifier: Callable[[Resource], EvidenceResponse],
        allowed_namespace: str,
    ) -> None:
        self._llm = llm
        self._discoverer = discoverer
        self._verifier = verifier
        self._allowed_namespace = allowed_namespace

    def prepare(self, description: str) -> IncidentPreparation:
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Enter an incident description.")

        classification = self._classify(description.strip())
        if (
            classification.resource_confidence == "high"
            and classification.resource_kind in {"Pod", "Deployment"}
            and classification.resource_name is not None
        ):
            selected = Resource(
                kind=classification.resource_kind,
                namespace=self._allowed_namespace,
                name=classification.resource_name,
            )
            preparation = IncidentPreparation(
                incident_description=description.strip(),
                classification=classification,
                candidates=[],
                selected_resource=selected,
                suggested_candidate_ids=[],
                clarification_message=None,
            )
            try:
                self.verify_selection(
                    preparation,
                    resource_kind=selected.kind,
                    resource_name=selected.name,
                )
            except ResourceNotFoundError:
                trace_event(
                    "intake.resource_name_rejected",
                    level=30,
                    reason="not_found",
                    resolution="discovery_or_clarification",
                )
                classification = classification.model_copy(
                    update={
                        "resource_kind": "Unknown",
                        "resource_name": None,
                        "resource_confidence": "low",
                    }
                )
            else:
                trace_event(
                    "intake.resource_selection_completed",
                    selection_source="description",
                    confidence=classification.resource_confidence,
                    incident_type=classification.incident_type,
                    selected_resource=selected.name,
                    clarification_required=False,
                )
                return preparation

        discovery_started = time.perf_counter()
        trace_event(
            "kubernetes.discovery_requested",
            namespace=self._allowed_namespace,
        )
        try:
            candidates = [
                ResourceCandidate.model_validate(item)
                for item in self._discoverer()
            ]
        except Exception as exc:
            trace_event(
                "kubernetes.discovery_failed",
                level=40,
                failure_type=type(exc).__name__,
                failure_code=getattr(exc, "code", None),
                elapsed_ms=round((time.perf_counter() - discovery_started) * 1000),
            )
            raise
        trace_event(
            "kubernetes.discovery_response",
            namespace=self._allowed_namespace,
            candidate_count=len(candidates),
            candidate_inventory_sha256=fingerprint(
                json.dumps(
                    [
                        {
                            "candidate_id": item.candidate_id,
                            "kind": item.resource.kind,
                            "name": item.resource.name,
                        }
                        for item in candidates
                    ],
                    sort_keys=True,
                    separators=(",", ":"),
                )
            ),
            elapsed_ms=round((time.perf_counter() - discovery_started) * 1000),
        )
        if any(
            candidate.resource.namespace != self._allowed_namespace
            for candidate in candidates
        ):
            raise ValueError("Resource discovery returned an unauthorized namespace.")
        candidate_ids = [candidate.candidate_id for candidate in candidates]
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("Resource discovery returned duplicate candidate IDs.")

        kind_hint = self._resource_kind_hint(
            description.strip(), classification
        )
        kind_candidates = [
            candidate
            for candidate in candidates
            if kind_hint is None or candidate.resource.kind == kind_hint
        ]
        ranked_candidates = self._rank_candidates(
            description.strip(),
            kind_candidates,
            classification.incident_type,
        )
        trace_event(
            "intake.resource_candidates_matched",
            incident_type=classification.incident_type,
            resource_kind=kind_hint,
            discovered_count=len(candidates),
            matching_count=len(ranked_candidates),
        )
        if not ranked_candidates:
            return IncidentPreparation(
                incident_description=description.strip(),
                classification=classification,
                candidates=candidates,
                selected_resource=None,
                suggested_candidate_ids=[],
                clarification_message=(
                    "No resources were found in the approved namespace. "
                    "Enter a pod or deployment name to verify."
                    if not candidates
                    else "No discovered resource currently matches the reported "
                    "symptoms. Provide the affected pod or deployment name "
                    "or refine the incident description."
                ),
            )

        response = self._select_resource(
            description.strip(), classification, ranked_candidates
        )
        candidate_by_id = {item.candidate_id: item for item in ranked_candidates}
        returned_ids = [*response.candidate_ids]
        if response.selected_candidate_id is not None:
            returned_ids.append(response.selected_candidate_id)
        if any(candidate_id not in candidate_by_id for candidate_id in returned_ids):
            raise InvalidBedrockResponseError(
                "Bedrock selected a resource outside the discovered candidate set."
            )
        if response.selected_candidate_id is not None and (
            response.selected_candidate_id not in response.candidate_ids
        ):
            raise InvalidBedrockResponseError(
                "Bedrock selection is not included in its candidate list."
            )

        selected = None
        selected_candidate = None
        if (
            response.selected_candidate_id is not None
            and response.confidence == "high"
        ):
            candidate = candidate_by_id[response.selected_candidate_id]
            if (
                response.candidate_ids == [response.selected_candidate_id]
                and self._has_relevant_evidence(
                    candidate,
                    classification.incident_type,
                )
            ):
                selected_candidate = candidate
                selected = candidate.resource
        final_classification = classification
        if (
            classification.incident_type_confidence != "high"
            and response.incident_type_confidence == "high"
            and response.incident_type != "Unknown / Other"
            and selected_candidate is not None
            and self._has_relevant_evidence(
                selected_candidate,
                response.incident_type,
            )
        ):
            final_classification = classification.model_copy(
                update={
                    "incident_type": response.incident_type,
                    "incident_type_confidence": "high",
                }
            )
        suggested = response.candidate_ids or list(candidate_by_id)
        if selected is None:
            suggested = [
                item.candidate_id
                for item in ranked_candidates[:_MAX_CLARIFICATION_CANDIDATES]
            ]
        clarification_message = None
        if selected is None:
            if len(ranked_candidates) > _MAX_CLARIFICATION_CANDIDATES:
                clarification_message = (
                    f"Top {_MAX_CLARIFICATION_CANDIDATES} of "
                    f"{len(ranked_candidates)} matching resources are shown. "
                    "Select the affected resource or provide more details."
                )
            elif response.rationale == _OVERSIZED_INVENTORY:
                clarification_message = (
                    "The matching resource list is too large to compare "
                    "automatically. Select a suggested resource or provide more details."
                )
            else:
                clarification_message = (
                    "The affected resource could not be identified confidently. "
                    "Select a suggested resource or provide more details."
                )
        trace_event(
            "intake.resource_selection_completed",
            selected_candidate_id=response.selected_candidate_id,
            candidate_ids=response.candidate_ids[:40],
            confidence=response.confidence,
            incident_type=response.incident_type,
            selected_resource=selected.name if selected else None,
            clarification_required=selected is None,
        )
        return IncidentPreparation(
            incident_description=description.strip(),
            classification=final_classification,
            candidates=candidates,
            selected_resource=selected,
            suggested_candidate_ids=suggested,
            clarification_message=clarification_message,
        )

    @staticmethod
    def _resource_kind_hint(
        description: str,
        classification: IncidentClassification,
    ) -> ResourceKind | None:
        mentions_pod = re.search(
            r"\b(pods?|containers?)\b", description, re.IGNORECASE
        )
        mentions_deployment = re.search(
            r"\b(deployments?|rollouts?|replicas?)\b", description, re.IGNORECASE
        )
        if mentions_pod and not mentions_deployment:
            return "Pod"
        if mentions_deployment and not mentions_pod:
            return "Deployment"
        if classification.resource_kind in {"Pod", "Deployment"}:
            return classification.resource_kind
        if classification.incident_type == "Deployment Failure":
            return "Deployment"
        if classification.incident_type in {
            "CrashLoopBackOff", "ImagePullBackOff", "OOMKilled", "Pending Pod"
        }:
            return "Pod"
        return None

    @staticmethod
    def _rank_candidates(
        description: str,
        candidates: list[ResourceCandidate],
        incident_type: IncidentType,
    ) -> list[ResourceCandidate]:
        description_tokens = {
            token
            for token in re.findall(r"[a-z0-9]+", description.casefold())
            if token not in _RESOURCE_STOP_WORDS and len(token) > 1
        }
        if "oomkilled" in description_tokens:
            description_tokens.add("oom")

        def candidate_score(candidate: ResourceCandidate) -> int:
            evidence = candidate.evidence
            evidence_score = BedrockIncidentIntake._evidence_match_score(
                candidate, incident_type
            )
            name_parts = {
                token.casefold()
                for token in re.findall(
                    r"[a-z0-9]+",
                    candidate.resource.name
                    + " "
                    + " ".join(
                        str(value)
                        for value in (evidence.get("labels") or {}).values()
                    ),
                )
                if len(token) > 1
            }
            overlap = description_tokens & name_parts
            fuzzy_score = int(any(
                SequenceMatcher(None, mentioned, name_part).ratio() >= 0.8
                for mentioned in description_tokens - overlap
                for name_part in name_parts - overlap
                if min(len(mentioned), len(name_part)) >= 4
            ))
            return evidence_score + 4 * len(overlap) + fuzzy_score

        scored = [(candidate_score(candidate), candidate) for candidate in candidates]
        scored.sort(key=lambda item: item[0], reverse=True)
        return [candidate for score, candidate in scored if score > 0]

    @staticmethod
    def _evidence_match_score(
        candidate: ResourceCandidate,
        incident_type: IncidentType,
    ) -> int:
        evidence = candidate.evidence
        containers = evidence.get("containers", [])
        events = evidence.get("events", [])
        conditions = evidence.get("conditions", [])
        if incident_type == "CrashLoopBackOff":
            if any(
                container.get("waiting_reason") == "CrashLoopBackOff"
                for container in containers
            ):
                return 35
            if any(
                isinstance(container.get("restart_count"), int)
                and container["restart_count"] > 0
                for container in containers
            ):
                return 12
            if any(
                "crashloopbackoff" in str(event.get("message", "")).casefold()
                for event in events
            ):
                return 25
        elif incident_type == "ImagePullBackOff":
            if any(
                container.get("waiting_reason") in {"ImagePullBackOff", "ErrImagePull"}
                for container in containers
            ):
                return 35
            if any(
                event.get("reason") in {"Failed", "BackOff", "ErrImagePull"}
                and any(
                    term in str(event.get("message", "")).casefold()
                    for term in ("pull", "image", "manifest", "registry")
                )
                for event in events
            ):
                return 25
        elif incident_type == "OOMKilled":
            if any(
                container.get("termination_reason") == "OOMKilled"
                for container in containers
            ):
                return 35
            if any(
                "oomkilled" in str(event.get("message", "")).casefold()
                for event in events
            ):
                return 25
        elif incident_type == "Pending Pod":
            if any(
                condition.get("type") == "PodScheduled"
                and condition.get("status") == "False"
                for condition in conditions
            ) or any(
                event.get("reason") == "FailedScheduling"
                for event in events
            ):
                return 35
            if evidence.get("phase") == "Pending":
                return 3 if any(
                    container.get("waiting_reason") in {"ImagePullBackOff", "ErrImagePull"}
                    for container in containers
                ) else 12
        elif incident_type == "Deployment Failure":
            if any(
                condition.get("reason") == "ProgressDeadlineExceeded"
                for condition in conditions
            ):
                return 35
            if BedrockIncidentIntake._has_relevant_evidence(candidate, incident_type):
                return 20
        elif incident_type == "Unknown / Other":
            if BedrockIncidentIntake._has_relevant_evidence(candidate, incident_type):
                return 8
        return 0

    @staticmethod
    def _has_relevant_evidence(
        candidate: ResourceCandidate,
        incident_type: IncidentType,
    ) -> bool:
        evidence = candidate.evidence
        if candidate.resource.kind == "Deployment":
            desired = evidence.get("desired_replicas")
            ready = evidence.get("ready_replicas")
            available = evidence.get("available_replicas")
            rollout_failed = any(
                condition.get("reason") == "ProgressDeadlineExceeded"
                or (
                    condition.get("type") == "Available"
                    and condition.get("status") == "False"
                )
                for condition in evidence.get("conditions", [])
            )
            unhealthy = rollout_failed or (
                isinstance(desired, int)
                and desired > 0
                and (
                    (isinstance(ready, int) and ready < desired)
                    or (isinstance(available, int) and available < desired)
                )
            )
            return incident_type in {"Deployment Failure", "Unknown / Other"} and unhealthy

        phase = evidence.get("phase")
        containers = evidence.get("containers", [])
        if incident_type == "CrashLoopBackOff":
            return any(
                container.get("waiting_reason") == "CrashLoopBackOff"
                or (
                    isinstance(container.get("restart_count"), int)
                    and container["restart_count"] > 0
                )
                for container in containers
            )
        if incident_type == "ImagePullBackOff":
            return any(
                container.get("waiting_reason") in {"ImagePullBackOff", "ErrImagePull"}
                for container in containers
            )
        if incident_type == "OOMKilled":
            return any(
                container.get("termination_reason") == "OOMKilled"
                for container in containers
            )
        if incident_type == "Pending Pod":
            return phase == "Pending"
        if incident_type == "Deployment Failure":
            return any(
                name
                for name in evidence.get("matching_deployments", [])
            ) and (
                phase != "Running"
                or any(
                    isinstance(container.get("restart_count"), int)
                    and container["restart_count"] > 0
                    for container in containers
                )
            )
        return (
            (phase is not None and phase not in {"Running", "Succeeded"})
            or any(
                container.get("waiting_reason")
                or container.get("termination_reason")
                or (
                    isinstance(container.get("restart_count"), int)
                    and container["restart_count"] > 0
                )
                for container in containers
            )
            or any(
                condition.get("status") == "False"
                for condition in evidence.get("conditions", [])
            )
        )

    def verify_selection(
        self,
        preparation: IncidentPreparation,
        *,
        candidate_id: str | None = None,
        resource_kind: str | None = None,
        resource_name: str | None = None,
    ) -> Resource:
        candidate_by_id = {
            candidate.candidate_id: candidate
            for candidate in preparation.candidates
        }
        if candidate_id:
            candidate = candidate_by_id.get(candidate_id)
            if candidate is None:
                raise ResourceSelectionError(
                    "Select a resource from the discovered candidate list."
                )
            resource = candidate.resource
        else:
            if resource_kind not in {"Pod", "Deployment"}:
                raise ResourceSelectionError("Select Pod or Deployment as the resource type.")
            if (
                not isinstance(resource_name, str)
                or len(resource_name) > 253
                or not _NAME.fullmatch(resource_name)
                or any(
                    len(part) > 63 or not _LABEL.fullmatch(part)
                    for part in resource_name.split(".")
                )
            ):
                raise ResourceSelectionError("Enter a valid Kubernetes resource name.")
            resource = Resource(
                kind=resource_kind,
                namespace=self._allowed_namespace,
                name=resource_name,
            )

        if resource.namespace != self._allowed_namespace:
            raise ResourceSelectionError("Only the approved namespace is allowed.")
        verification_started = time.perf_counter()
        trace_event(
            "kubernetes.resource_verification_requested",
            resource_kind=resource.kind,
            resource_name=resource.name,
            namespace=resource.namespace,
        )
        try:
            response = EvidenceResponse.model_validate(self._verifier(resource))
        except Exception as exc:
            trace_event(
                "kubernetes.resource_verification_failed",
                level=40,
                resource_kind=resource.kind,
                resource_name=resource.name,
                namespace=resource.namespace,
                failure_type=type(exc).__name__,
                elapsed_ms=round((time.perf_counter() - verification_started) * 1000),
            )
            raise
        trace_event(
            "kubernetes.resource_verification_response",
            resource_kind=resource.kind,
            resource_name=resource.name,
            namespace=resource.namespace,
            status=response.status,
            error_code=response.error.code if response.error else None,
            evidence_keys=sorted(str(key) for key in response.evidence.keys())[:50],
            evidence_sha256=fingerprint(response.model_dump_json()),
            elapsed_ms=round((time.perf_counter() - verification_started) * 1000),
        )
        if response.resource != resource:
            raise ResourceSelectionError(
                "Kubernetes verification returned evidence for a different resource."
            )
        try:
            status = response.status
            error = response.error
        except AttributeError as exc:
            raise ResourceSelectionError(
                "The Kubernetes verifier returned an invalid response."
            ) from exc
        if status != "success":
            if error is None:
                raise ResourceSelectionError(
                    "Kubernetes returned an incomplete error while verifying the "
                    "selected resource."
                )
            code = error.code
            if code in {"NOT_FOUND", "RESOURCE_NOT_FOUND"}:
                raise ResourceNotFoundError(
                    "That resource was not found in online-boutique. Refresh the "
                    "candidate list or check the name."
                )
            raise ResourceSelectionError(
                f"Kubernetes could not verify the selected resource ({code})."
            )
        return resource

    def _classify(self, description: str) -> IncidentClassification:
        with operation_scope("incident_classification"):
            response = self._llm.invoke_json(
                system_prompt=INCIDENT_CLASSIFICATION_PROMPT,
                payload={"incident_description": description},
                output_model=ClassificationResponse,
            )
        if response.resource_name is not None:
            name = response.resource_name.strip()
            if (
                not name
                or not _NAME.fullmatch(name)
                or re.search(
                    rf"(?<![\w.-]){re.escape(name)}(?![\w-]|\.\w)",
                    description,
                ) is None
            ):
                trace_event(
                    "intake.resource_name_rejected",
                    level=30,
                    reason="invalid_or_not_explicitly_named",
                    resolution="discovery_or_clarification",
                )
                response.resource_name = None
                response.resource_confidence = "low"
            else:
                response.resource_name = name
        incident_type = response.incident_type
        if response.incident_type_confidence == "low":
            incident_type = "Unknown / Other"
        resource_kind = response.resource_kind
        resource_name = response.resource_name
        if resource_kind == "Unknown" or response.resource_confidence != "high":
            resource_name = None
        try:
            classification = IncidentClassification(
                incident_type=incident_type,
                incident_type_confidence=response.incident_type_confidence,
                resource_kind=resource_kind,
                resource_name=resource_name,
                resource_confidence=response.resource_confidence,
                rationale=response.rationale[:500],
            )
            trace_event(
                "intake.incident_classification_completed",
                incident_type=classification.incident_type,
                incident_type_confidence=classification.incident_type_confidence,
                resource_kind=classification.resource_kind,
                resource_name=classification.resource_name,
                resource_confidence=classification.resource_confidence,
            )
            return classification
        except ValidationError as exc:
            raise InvalidBedrockResponseError(
                "Bedrock classification did not match the incident schema."
            ) from exc

    def _select_resource(
        self,
        description: str,
        classification: IncidentClassification,
        candidates: list[ResourceCandidate],
    ) -> ResourceSelection:
        offered = candidates[:_MAX_CANDIDATES_FOR_MODEL]
        payload = {
            "incident_description": description,
            "classification": classification.model_dump(mode="json"),
            "candidate_inventory_truncated": len(candidates) > len(offered),
            "candidates": [
                {
                    "candidate_id": item.candidate_id,
                    "kind": item.resource.kind,
                    "name": item.resource.name,
                    "evidence": item.evidence,
                }
                for item in offered
            ],
        }
        # Do not let prompt truncation hide candidates and imply uniqueness.
        too_large = (
            len(candidates) > len(offered)
            or len(json.dumps(payload, ensure_ascii=False)) > _MAX_SELECTION_PAYLOAD_CHARS
        )
        if not too_large:
            try:
                sanitized = sanitize_for_prompt(payload)
                safe_candidates = (
                    sanitized.get("candidates") if isinstance(sanitized, dict) else None
                )
                too_large = (
                    not isinstance(safe_candidates, list)
                    or len(safe_candidates) != len(offered)
                    or any(
                        not isinstance(safe, dict)
                        or safe.get("candidate_id") != original.candidate_id
                        or safe.get("name") != original.resource.name
                        or safe.get("kind") != original.resource.kind
                        for safe, original in zip(safe_candidates, offered)
                    )
                )
            except BedrockInputSizeError:
                too_large = True
        if too_large:
            trace_event(
                "intake.resource_selection_context_too_large",
                candidate_count=len(candidates),
                level=30,
            )
            return ResourceSelection(
                selected_candidate_id=None,
                candidate_ids=[],
                confidence="low",
                incident_type=classification.incident_type,
                incident_type_confidence=classification.incident_type_confidence,
                rationale=_OVERSIZED_INVENTORY,
            )
        with operation_scope("resource_selection"):
            response = self._llm.invoke_json(
                system_prompt=RESOURCE_SELECTION_PROMPT,
                payload=payload,
                output_model=SelectionResponse,
            )
        if len(response.candidate_ids) != len(set(response.candidate_ids)):
            raise InvalidBedrockResponseError(
                "Bedrock returned duplicate resource candidates."
            )
        if response.incident_type_confidence != "high":
            response.incident_type = classification.incident_type
        try:
            selection = ResourceSelection.model_validate(response.model_dump())
            trace_event(
                "intake.resource_selection_model_response",
                selected_candidate_id=selection.selected_candidate_id,
                candidate_ids=selection.candidate_ids[:40],
                confidence=selection.confidence,
                incident_type=selection.incident_type,
                incident_type_confidence=selection.incident_type_confidence,
            )
            return selection
        except ValidationError as exc:
            raise InvalidBedrockResponseError(
                "Bedrock resource selection did not match the required schema."
            ) from exc
