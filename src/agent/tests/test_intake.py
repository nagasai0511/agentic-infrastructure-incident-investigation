from datetime import datetime, timezone

import pytest

from src.agent.bedrock import BedrockInputSizeError, InvalidBedrockResponseError
from src.agent.intake import BedrockIncidentIntake
from src.agent.state import (
    EvidenceResponse,
    Resource,
    ResourceCandidate,
)

NAMESPACE = "online-boutique"


class SequenceLLM:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def invoke_json(self, *, system_prompt, payload, output_model):
        self.calls.append((system_prompt, payload, output_model))
        return output_model.model_validate(self.responses.pop(0))


def classification(
    incident_type="CrashLoopBackOff",
    *,
    confidence="high",
    resource_kind="Pod",
    resource_name=None,
    resource_confidence="low",
):
    return {
        "incident_type": incident_type,
        "incident_type_confidence": confidence,
        "resource_kind": resource_kind,
        "resource_name": resource_name,
        "resource_confidence": resource_confidence,
        "rationale": "Classification from the supplied description.",
    }


def selection(
    candidate_id=None,
    *,
    confidence="high",
    candidate_ids=None,
    incident_type="CrashLoopBackOff",
    incident_type_confidence="low",
):
    return {
        "selected_candidate_id": candidate_id,
        "candidate_ids": candidate_ids or ([candidate_id] if candidate_id else []),
        "confidence": confidence,
        "incident_type": incident_type,
        "incident_type_confidence": incident_type_confidence,
        "rationale": "Live evidence supports this resource.",
    }


def candidate(kind="Pod", name="frontend-123", evidence=None):
    return ResourceCandidate(
        candidate_id=f"{kind}/{name}",
        resource=Resource(kind=kind, namespace=NAMESPACE, name=name),
        evidence=evidence or {},
    )


def make_intake(llm, candidates, verified_status="success", error_code=None):
    verified = []

    def verify(resource):
        verified.append(resource)
        return EvidenceResponse(
            tool_name="get_pod_details" if resource.kind == "Pod" else "get_deployment_details",
            status=verified_status,
            resource=resource,
            evidence={},
            source="kubernetes_api",
            collected_at=datetime.now(timezone.utc),
            error=(
                {"code": error_code, "message": "Resource could not be verified."}
                if error_code
                else None
            ),
        )

    intake = BedrockIncidentIntake(
        llm,
        discoverer=lambda: candidates,
        verifier=verify,
        allowed_namespace=NAMESPACE,
    )
    return intake, verified


@pytest.mark.parametrize(
    ("description", "incident_type", "kind", "evidence"),
    [
        (
            "The frontend pod is in CrashLoopBackOff and keeps restarting.",
            "CrashLoopBackOff",
            "Pod",
            {"phase": "Running", "containers": [{"restart_count": 2}]},
        ),
        (
            "The frontend container cannot download its image and shows ImagePullBackOff.",
            "ImagePullBackOff",
            "Pod",
            {"phase": "Pending", "containers": [{"waiting_reason": "ImagePullBackOff"}]},
        ),
        (
            "The checkout container was terminated with OOMKilled.",
            "OOMKilled",
            "Pod",
            {"phase": "Running", "containers": [{"termination_reason": "OOMKilled"}]},
        ),
        (
            "The checkout pod is stuck in Pending and cannot be scheduled.",
            "Pending Pod",
            "Pod",
            {"phase": "Pending", "containers": []},
        ),
        (
            "The frontend deployment rollout failed and has no available replicas.",
            "Deployment Failure",
            "Deployment",
            {
                "desired_replicas": 3,
                "ready_replicas": 1,
                "available_replicas": 1,
                "conditions": [],
            },
        ),
    ],
)
def test_classifies_incident_and_selects_only_with_matching_live_evidence(
    description, incident_type, kind, evidence
):
    resource_candidate = candidate(kind, evidence=evidence)
    llm = SequenceLLM(
        [
            classification(
                incident_type,
                resource_kind=kind,
            ),
            selection(resource_candidate.candidate_id),
        ]
    )
    unrelated = [
        candidate(
            name=f"healthy-{index}",
            evidence={"phase": "Running", "containers": [{"restart_count": 0}]},
        )
        for index in range(45)
    ]
    intake, _ = make_intake(llm, [*unrelated, resource_candidate])

    prepared = intake.prepare(description)

    assert prepared.classification.incident_type == incident_type
    assert prepared.selected_resource == resource_candidate.resource
    assert llm.calls[0][1]["incident_description"] == description
    assert len(llm.calls) == 2
    assert [
        item["candidate_id"] for item in llm.calls[1][1]["candidates"]
    ] == [resource_candidate.candidate_id]


@pytest.mark.parametrize("has_match", [False, True])
def test_nonexistent_name_hint_falls_back_to_symptom_matching(has_match):
    matched = candidate(
        name="incident-pending-test",
        evidence={"phase": "Pending", "containers": []},
    )
    llm = SequenceLLM(
        [
            classification(
                "Pending Pod",
                resource_name="pending-test",
                resource_confidence="high",
            ),
            selection(matched.candidate_id, incident_type="Pending Pod"),
        ]
    )
    intake, verified = make_intake(
        llm,
        [matched] if has_match else [],
        verified_status="error",
        error_code="NOT_FOUND",
    )

    prepared = intake.prepare(
        "Investigate the pending-test workload; a pod cannot be scheduled."
    )

    assert verified == [
        Resource(kind="Pod", namespace=NAMESPACE, name="pending-test")
    ]
    assert prepared.classification.resource_name is None
    assert prepared.classification.incident_type == "Pending Pod"
    if has_match:
        assert prepared.selected_resource == matched.resource
        assert prepared.clarification_message is None
    else:
        assert prepared.selected_resource is None
        assert prepared.clarification_message


def test_confident_selection_uses_context_among_multiple_pending_pods():
    pending = candidate(
        name="unscheduled-123",
        evidence={"phase": "Pending", "containers": []},
    )
    image_pull = candidate(
        name="image-pull-123",
        evidence={
            "phase": "Pending",
            "containers": [{"waiting_reason": "ImagePullBackOff"}],
        },
    )
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(pending.candidate_id, incident_type="Pending Pod"),
        ]
    )
    intake, _ = make_intake(llm, [image_pull, pending])

    prepared = intake.prepare("A pod is Pending and cannot be scheduled.")

    assert prepared.selected_resource == pending.resource
    assert [
        item["candidate_id"] for item in llm.calls[1][1]["candidates"]
    ] == [pending.candidate_id, image_pull.candidate_id]


@pytest.mark.parametrize(
    ("description", "incident_type", "kind", "name"),
    [
        (
            "Pod `incident-imagepull-test` in namespace `online-boutique` is in "
            "ImagePullBackOff. Inspect its image status and pod events.",
            "ImagePullBackOff",
            "Pod",
            "incident-imagepull-test",
        ),
        (
            "Pod `incident-oom-test` in namespace `online-boutique` terminated "
            "unexpectedly. Check whether it was OOMKilled.",
            "OOMKilled",
            "Pod",
            "incident-oom-test",
        ),
        (
            "Pod `incident-pending-test` in namespace `online-boutique` is Pending. "
            "Inspect its scheduling status and events.",
            "Pending Pod",
            "Pod",
            "incident-pending-test",
        ),
        (
            "Deployment `incident-deployment-failure` in namespace "
            "`online-boutique` has no available replicas.",
            "Deployment Failure",
            "Deployment",
            "incident-deployment-failure",
        ),
    ],
)
def test_explicit_resource_bypasses_oversized_inventory_selection(
    description, incident_type, kind, name
):
    candidates = [candidate(name=f"other-{index}") for index in range(45)]
    selected = candidate(kind, name=name)
    candidates.append(selected)
    llm = SequenceLLM(
        [
            classification(
                incident_type,
                resource_kind=kind,
                resource_name=name,
                resource_confidence="high",
            ),
            selection(selected.candidate_id),
        ]
    )
    intake, verified = make_intake(llm, candidates)

    prepared = intake.prepare(description)

    assert prepared.selected_resource == selected.resource
    assert prepared.clarification_message is None
    assert prepared.incident_description == description
    assert len(llm.calls) == 1
    assert verified == [selected.resource]


@pytest.mark.parametrize("has_candidates", [False, True])
def test_explicit_resource_does_not_require_a_confirmed_incident(has_candidates):
    selected = candidate(
        evidence={"phase": "Running", "containers": [{"restart_count": 0}]}
    )
    llm = SequenceLLM(
        [
            classification(
                "Unknown / Other",
                confidence="low",
                resource_name=selected.resource.name,
                resource_confidence="high",
            ),
            selection(selected.candidate_id),
        ]
    )
    intake, _ = make_intake(llm, [selected] if has_candidates else [])

    prepared = intake.prepare("Please investigate pod frontend-123.")

    assert prepared.selected_resource == selected.resource
    assert prepared.classification.incident_type == "Unknown / Other"
    assert prepared.classification.incident_type_confidence == "low"
    assert prepared.clarification_message is None
    assert len(llm.calls) == 1


def test_low_confidence_classification_stays_unknown():
    llm = SequenceLLM(
        [
            classification(
                "CrashLoopBackOff",
                confidence="low",
                resource_kind="Unknown",
                resource_confidence="low",
            ),
            selection(None, confidence="low"),
        ]
    )
    intake, _ = make_intake(
        llm,
        [
            candidate(
                evidence={
                    "phase": "Running",
                    "containers": [{"waiting_reason": "CrashLoopBackOff"}],
                }
            )
        ],
    )

    prepared = intake.prepare("Something seems wrong with the application.")

    assert prepared.classification.incident_type == "Unknown / Other"
    assert prepared.selected_resource is None


@pytest.mark.parametrize("matching_count", [20, 45])
def test_large_discovery_inventory_requests_clarification_without_model_selection(
    matching_count,
):
    candidates = [
        candidate(name=f"pod-{index}", evidence={
            "phase": "Pending",
            "events": [{"message": "x" * 300} for _ in range(5)],
        })
        for index in range(matching_count)
    ]
    llm = SequenceLLM([classification("Pending Pod")])
    intake, _ = make_intake(llm, candidates)

    prepared = intake.prepare("A pod is stuck Pending.")

    assert prepared.selected_resource is None
    assert prepared.suggested_candidate_ids == [
        item.candidate_id for item in candidates[:5]
    ]
    assert f"Top 5 of {matching_count}" in prepared.clarification_message
    assert len(llm.calls) == 1


def test_dropdown_limit_does_not_prevent_confident_selection_from_full_inventory():
    matches = [
        candidate(name=f"frontend-{index}", evidence={"phase": "Pending"})
        for index in range(6)
    ]
    matches[-1].evidence["conditions"] = [
        {"type": "PodScheduled", "status": "False"}
    ]
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(matches[-1].candidate_id, incident_type="Pending Pod"),
        ]
    )
    intake, _ = make_intake(llm, matches)

    prepared = intake.prepare("Investigate the frontend pod that cannot be scheduled.")

    assert prepared.selected_resource == matches[-1].resource
    assert {item["candidate_id"] for item in llm.calls[1][1]["candidates"]} == {
        item.candidate_id for item in matches
    }


@pytest.mark.parametrize("failure", ["size", "missing_identity"])
def test_sanitization_loss_requests_clarification(monkeypatch, failure):
    def sanitize(_payload):
        if failure == "size":
            raise BedrockInputSizeError("Input is too large.")
        return {"candidates": [{}]}

    monkeypatch.setattr("src.agent.intake.sanitize_for_prompt", sanitize)
    resource_candidate = candidate(evidence={"phase": "Pending"})
    llm = SequenceLLM([classification("Pending Pod")])
    intake, _ = make_intake(llm, [resource_candidate])

    prepared = intake.prepare("A pod is stuck Pending.")

    assert prepared.selected_resource is None
    assert prepared.suggested_candidate_ids == [resource_candidate.candidate_id]
    assert len(llm.calls) == 1


def test_live_evidence_can_refine_unknown_classification():
    resource_candidate = candidate(
        evidence={
            "phase": "Running",
            "containers": [{"waiting_reason": "CrashLoopBackOff"}],
        }
    )
    llm = SequenceLLM(
        [
            classification(
                "Unknown / Other",
                confidence="low",
                resource_kind="Unknown",
                resource_confidence="low",
            ),
            selection(
                resource_candidate.candidate_id,
                incident_type="CrashLoopBackOff",
                incident_type_confidence="high",
            ),
        ]
    )
    intake, _ = make_intake(llm, [resource_candidate])

    prepared = intake.prepare("The frontend service is unavailable.")

    assert prepared.classification.incident_type == "CrashLoopBackOff"
    assert prepared.classification.incident_type_confidence == "high"
    assert prepared.selected_resource == resource_candidate.resource


def test_live_selection_does_not_overwrite_confident_classification():
    resource_candidate = candidate(
        evidence={
            "phase": "Running",
            "containers": [
                {"termination_reason": "OOMKilled", "restart_count": 1}
            ],
        }
    )
    llm = SequenceLLM(
        [
            classification("OOMKilled"),
            selection(
                resource_candidate.candidate_id,
                incident_type="CrashLoopBackOff",
                incident_type_confidence="high",
            ),
        ]
    )
    intake, _ = make_intake(llm, [resource_candidate])

    prepared = intake.prepare("The container was OOMKilled.")

    assert prepared.classification.incident_type == "OOMKilled"


@pytest.mark.parametrize(
    "description",
    [
        "The frontend pods are pending.",
        "Pod frontend-123 or frontend-456 is pending; I do not know which.",
    ],
)
def test_ambiguous_candidates_require_user_selection(description):
    candidates = [
        candidate(name="frontend-123", evidence={"phase": "Pending"}),
        candidate(name="frontend-456", evidence={"phase": "Pending"}),
    ]
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(
                None,
                confidence="medium",
                candidate_ids=[item.candidate_id for item in candidates],
            ),
        ]
    )
    unrelated = [
        candidate(name=f"healthy-{index}", evidence={"phase": "Running"})
        for index in range(45)
    ]
    intake, _ = make_intake(llm, [*unrelated, *candidates])

    prepared = intake.prepare(description)

    assert prepared.selected_resource is None
    assert prepared.suggested_candidate_ids == [
        "Pod/frontend-123",
        "Pod/frontend-456",
    ]
    assert prepared.clarification_message
    assert [
        item["candidate_id"] for item in llm.calls[1][1]["candidates"]
    ] == [item.candidate_id for item in candidates]


def test_no_matching_resources_returns_clarification_without_model_selection():
    llm = SequenceLLM([classification("Unknown / Other", confidence="low")])
    intake, _ = make_intake(llm, [])

    prepared = intake.prepare("The application is slow.")

    assert prepared.candidates == []
    assert prepared.selected_resource is None
    assert prepared.clarification_message
    assert len(llm.calls) == 1


def test_model_candidate_id_must_be_in_discovered_inventory():
    llm = SequenceLLM(
        [
            classification(),
            selection("Pod/not-discovered"),
        ]
    )
    intake, _ = make_intake(
        llm,
        [candidate(evidence={"phase": "Running", "containers": [{"restart_count": 1}]})],
    )

    with pytest.raises(InvalidBedrockResponseError, match="outside the discovered"):
        intake.prepare("Frontend is restarting.")


@pytest.mark.parametrize(
    ("name", "description"),
    [
        ("frontend-123", "The frontend application is unavailable."),
        ("frontend", "Pod frontend-123 is unhealthy."),
        ("frontend-123", "Pod frontend-123-canary is unhealthy."),
        ("frontend", "Pod frontend.example is unhealthy."),
        ("frontend", "Pod FRONTEND is unhealthy."),
        ("oom", "A container was OOMKilled. Investigate its memory failure."),
        ("", "A container terminated unexpectedly."),
        ("bad/name", "A container terminated unexpectedly."),
    ],
)
def test_unverified_resource_name_requests_clarification(name, description):
    llm = SequenceLLM(
        [
            classification(resource_name=name, resource_confidence="high"),
        ]
    )
    intake, verified = make_intake(llm, [])

    prepared = intake.prepare(description)

    assert prepared.selected_resource is None
    assert prepared.clarification_message
    assert prepared.classification.resource_kind == "Pod"
    assert prepared.classification.resource_name is None
    assert prepared.classification.resource_confidence == "low"
    assert prepared.classification.incident_type == "CrashLoopBackOff"
    assert prepared.incident_description == description
    assert verified == []


def test_unverified_name_preserves_pod_type_and_medium_incident_classification():
    llm = SequenceLLM(
        [
            classification(
                "OOMKilled",
                confidence="medium",
                resource_kind="Pod",
                resource_name="oom",
                resource_confidence="high",
            ),
            selection(None, confidence="medium", candidate_ids=[]),
        ]
    )
    candidates = [
        candidate(
            name=f"pod-{index}",
            evidence={
                "phase": "Running",
                "containers": [{"termination_reason": "OOMKilled"}],
            },
        )
        for index in range(8)
    ]
    intake, _ = make_intake(llm, candidates)

    prepared = intake.prepare("A pod was OOMKilled; investigate the memory termination.")

    assert prepared.classification.incident_type == "OOMKilled"
    assert prepared.classification.incident_type_confidence == "medium"
    assert prepared.classification.resource_kind == "Pod"
    assert prepared.classification.resource_name is None
    assert prepared.suggested_candidate_ids == [
        item.candidate_id for item in candidates[:5]
    ]
    assert len(llm.calls[1][1]["candidates"]) == 8


def test_resource_candidates_are_ranked_by_description_name_match():
    close_match = candidate(
        name="incident-oom-test",
        evidence={
            "phase": "Running",
            "containers": [{"termination_reason": "OOMKilled"}],
        },
    )
    other_matches = [
        candidate(
            name=f"oom-pod-{index}",
            evidence={
                "phase": "Running",
                "containers": [{"termination_reason": "OOMKilled"}],
            },
        )
        for index in range(7)
    ]
    unrelated = candidate(
        name="checkout",
        evidence={"phase": "Running", "containers": [{"restart_count": 0}]},
    )
    llm = SequenceLLM(
        [
            classification(
                "OOMKilled",
                confidence="medium",
                resource_kind="Pod",
                resource_name="oom",
                resource_confidence="high",
            ),
            selection(None, confidence="medium"),
        ]
    )
    intake, _ = make_intake(llm, [unrelated, *other_matches, close_match])

    prepared = intake.prepare(
        "Investigate the OOM incident test pod killed for memory."
    )

    assert prepared.selected_resource is None
    assert prepared.suggested_candidate_ids[0] == close_match.candidate_id
    assert len(prepared.suggested_candidate_ids) == 5
    assert unrelated.candidate_id not in prepared.suggested_candidate_ids


@pytest.mark.parametrize("kind_hint", ["Pod", "Unknown", "Deployment"])
def test_pod_description_filters_out_deployment_candidates(kind_hint):
    pod = candidate(
        name="incident-oom-test",
        evidence={
            "phase": "Running",
            "containers": [{"termination_reason": "OOMKilled"}],
        },
    )
    deployment = candidate(
        kind="Deployment",
        name="incident-oom-deployment",
        evidence={
            "desired_replicas": 3,
            "ready_replicas": 0,
            "available_replicas": 0,
            "conditions": [],
        },
    )
    llm = SequenceLLM(
        [
            classification(
                "OOMKilled",
                confidence="medium",
                resource_kind=kind_hint,
                resource_name="oom",
                resource_confidence="high",
            ),
            selection(pod.candidate_id, incident_type="OOMKilled"),
        ]
    )
    intake, _ = make_intake(llm, [deployment, pod])

    prepared = intake.prepare("A pod is OOMKilled; investigate its memory use.")

    assert prepared.selected_resource == pod.resource
    assert [
        item["candidate_id"] for item in llm.calls[1][1]["candidates"]
    ] == [pod.candidate_id]


def test_unverified_name_can_be_resolved_from_supported_discovery():
    selected = candidate(
        evidence={
            "phase": "Running",
            "containers": [{"termination_reason": "OOMKilled"}],
        },
    )
    llm = SequenceLLM(
        [
            classification(
                "OOMKilled",
                resource_name="oom",
                resource_confidence="high",
            ),
            selection(selected.candidate_id, incident_type="OOMKilled"),
        ]
    )
    intake, _ = make_intake(llm, [selected])

    prepared = intake.prepare("A container was OOMKilled. Investigate the memory failure.")

    assert prepared.selected_resource == selected.resource
    assert prepared.classification.incident_type == "OOMKilled"
    assert prepared.classification.incident_type_confidence == "high"
    assert llm.calls[1][1]["classification"]["resource_name"] is None
    assert llm.calls[1][1]["classification"]["resource_confidence"] == "low"


def test_selected_candidate_is_verified_before_investigation():
    selected = candidate(
        evidence={"phase": "Pending", "containers": []},
    )
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(selected.candidate_id),
        ]
    )
    intake, verified = make_intake(llm, [selected])
    prepared = intake.prepare("The frontend pod is pending.")

    resource = intake.verify_selection(prepared, candidate_id=selected.candidate_id)

    assert resource == selected.resource
    assert verified == [selected.resource]


def test_invalid_candidate_or_nonexistent_manual_resource_is_rejected():
    selected = candidate(
        evidence={"phase": "Pending", "containers": []},
    )
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(None, confidence="medium"),
        ]
    )
    intake, verified = make_intake(
        llm,
        [selected],
        verified_status="error",
        error_code="NOT_FOUND",
    )
    prepared = intake.prepare("The frontend pod is pending.")

    with pytest.raises(ValueError, match="candidate list"):
        intake.verify_selection(prepared, candidate_id="Pod/other")
    with pytest.raises(ValueError, match="not found"):
        intake.verify_selection(
            prepared,
            resource_kind="Pod",
            resource_name="manual-name",
        )
    assert len(verified) == 1


@pytest.mark.parametrize(
    ("resource_kind", "resource_name", "expected_error"),
    [
        ("Pod", "bad/name", "valid Kubernetes resource"),
        ("Node", "worker-1", "Select Pod or Deployment"),
        ("Deployment", "invalid..name", "valid Kubernetes resource"),
    ],
)
def test_invalid_manual_resource_selection_is_rejected(
    resource_kind, resource_name, expected_error
):
    llm = SequenceLLM([classification()])
    intake, verified = make_intake(llm, [])
    prepared = intake.prepare("The application is unavailable.")

    with pytest.raises(ValueError, match=expected_error):
        intake.verify_selection(
            prepared,
            resource_kind=resource_kind,
            resource_name=resource_name,
        )
    assert not verified


def test_verification_cannot_substitute_a_different_resource():
    llm = SequenceLLM([classification()])

    def verify(resource):
        assert resource.name == "frontend"
        return EvidenceResponse(
            tool_name="get_pod_details",
            status="success",
            resource=Resource(kind="Pod", namespace=NAMESPACE, name="other-pod"),
            evidence={},
            source="kubernetes_api",
            collected_at=datetime.now(timezone.utc),
            error=None,
        )

    intake = BedrockIncidentIntake(
        llm,
        discoverer=lambda: [],
        verifier=verify,
        allowed_namespace=NAMESPACE,
    )
    prepared = intake.prepare("The application is unavailable.")

    with pytest.raises(ValueError, match="different resource"):
        intake.verify_selection(
            prepared,
            resource_kind="Pod",
            resource_name="frontend",
        )


def test_name_match_without_live_incident_evidence_only_suggests_for_clarification():
    selected = candidate(
        evidence={
            "phase": "Running",
            "ready_replicas": 1,
            "containers": [{"restart_count": 0}],
        },
    )
    llm = SequenceLLM(
        [
            classification(),
            selection(selected.candidate_id),
        ]
    )
    intake, _ = make_intake(llm, [selected])

    prepared = intake.prepare("The frontend application is unavailable.")

    assert prepared.selected_resource is None
    assert prepared.suggested_candidate_ids == [selected.candidate_id]
    assert "could not be identified confidently" in prepared.clarification_message
    assert len(llm.calls) == 2


def test_high_confidence_selection_with_multiple_suggestions_requires_clarification():
    selected = candidate(
        evidence={"phase": "Pending", "containers": []},
    )
    other = candidate(
        name="frontend-456",
        evidence={"phase": "Pending", "containers": []},
    )
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(
                selected.candidate_id,
                candidate_ids=[selected.candidate_id, other.candidate_id],
            ),
        ]
    )
    intake, _ = make_intake(llm, [selected, other])

    prepared = intake.prepare("The frontend pods are pending.")

    assert prepared.selected_resource is None


def test_uncertain_selection_keeps_all_matching_alternatives():
    matches = [
        candidate(name=f"pending-{index}", evidence={"phase": "Pending"})
        for index in range(2)
    ]
    llm = SequenceLLM(
        [
            classification("Pending Pod"),
            selection(
                matches[0].candidate_id,
                confidence="medium",
                incident_type="Pending Pod",
            ),
        ]
    )
    intake, _ = make_intake(
        llm, [candidate(name="healthy", evidence={"phase": "Running"}), *matches]
    )

    prepared = intake.prepare("A pod is Pending. Investigate the scheduling problem.")

    assert prepared.selected_resource is None
    assert prepared.suggested_candidate_ids == [item.candidate_id for item in matches]
