"""Explicit opt-in connectivity evaluation against a real AWS Bedrock model."""

import logging
import os
import re
from dataclasses import replace
from datetime import datetime, timezone
from typing import Literal

import pytest
from pydantic import BaseModel, ConfigDict

from src.agent.application import build_bedrock_graph
from src.agent.bedrock import BedrockLLM, BedrockSettings, create_chat_model
from src.agent.graph import investigate
from src.agent.state import EvidenceResponse, KnowledgeDocument, Resource
from src.agent.tools import ToolRegistry

pytestmark = [
    pytest.mark.bedrock_live,
    pytest.mark.skipif(
        os.environ.get("RUN_BEDROCK_LIVE_TESTS") != "1",
        reason="Set RUN_BEDROCK_LIVE_TESTS=1 to send a request to AWS Bedrock.",
    ),
]


class ConnectivityResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    status: Literal["ok"]


def test_bedrock_converse_live_connectivity():
    settings = BedrockSettings.from_environment()
    result = BedrockLLM(create_chat_model(settings)).invoke_json(
        system_prompt=(
            "Connectivity evaluation. Return only JSON "
            'with exactly this shape: {"status":"ok"}.'
        ),
        payload={"purpose": "minimal Bedrock connectivity evaluation"},
        output_model=ConnectivityResponse,
    )

    assert result.status == "ok"


def test_bedrock_live_image_pull_investigation():
    resource = Resource(
        kind="Pod", namespace="online-boutique", name="checkout-live-eval"
    )
    image = "registry.example.invalid/checkout:missing-tag"

    def pod_details(namespace: str, pod_name: str) -> EvidenceResponse:
        assert namespace == resource.namespace and pod_name == resource.name
        return EvidenceResponse(
            tool_name="get_pod_details",
            status="success",
            resource=resource,
            evidence={
                "phase": "Pending",
                "containers": [{
                    "container_name": "checkout",
                    "image": image,
                    "state": {"waiting": {"reason": "ImagePullBackOff"}},
                }],
            },
            source="synthetic_evaluation",
            collected_at=datetime.now(timezone.utc),
            error=None,
        )

    def pod_events(namespace: str, pod_name: str) -> EvidenceResponse:
        assert namespace == resource.namespace and pod_name == resource.name
        return EvidenceResponse(
            tool_name="get_pod_events",
            status="success",
            resource=resource,
            evidence={"events": [{
                "reason": "Failed",
                "message": f'Failed to pull image "{image}": manifest unknown',
            }]},
            source="synthetic_evaluation",
            collected_at=datetime.now(timezone.utc),
            error=None,
        )

    guidance = KnowledgeDocument(
        title="Synthetic image pull troubleshooting",
        section="Manifest lookup failure",
        source="synthetic_evaluation",
        metadata={},
        content=(
            "For manifest unknown, verify the image repository and tag exist "
            "and compare the configured image with the intended published image. "
            "ImagePullBackOff alone does not establish an authentication failure."
        ),
    )
    settings = replace(BedrockSettings.from_environment(), max_retries=0)
    graph = build_bedrock_graph(
        registry=ToolRegistry(
            {"get_pod_details": pod_details, "get_pod_events": pod_events},
            approved_namespace=resource.namespace,
            max_log_lines=100,
        ),
        retriever=lambda _state: [guidance],
        settings=settings,
        max_iterations=2,
        max_calls_per_iteration=2,
    )
    result = investigate(
        graph,
        incident_description=(
            "Synthetic evaluation: checkout-live-eval in online-boutique "
            "reports ImagePullBackOff. Investigate using pod details and pull "
            "events before proposing a cause."
        ),
        affected_resource=resource,
    )
    logging.getLogger(__name__).info(
        "Live Bedrock synthetic investigation result: %s",
        result.model_dump_json(indent=2),
    )

    calls = [call.tool_name for call in result.execution.tool_calls]
    assert set(calls) == {"get_pod_details", "get_pod_events"}
    assert len(calls) == 2
    causes = result.assessment.probable_causes
    assert causes
    assert any(
        re.search(r"manifest|tag|not found|does not exist", cause.statement, re.I)
        and any(
            result.evidence[ref.evidence_index].tool_name == "get_pod_events"
            for ref in cause.evidence_refs
        )
        for cause in causes
    )
    assert result.assessment.recommendations
    assert any(
        re.search(r"image|tag|manifest|repository", item.action, re.I)
        for item in result.assessment.recommendations
    )
    assert result.human_review_required
    assert result.execution.errors == []
