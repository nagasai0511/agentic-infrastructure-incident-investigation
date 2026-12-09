from datetime import datetime, timezone

import pytest

from src.agent.bedrock import BedrockSchemaValidationError, InvalidBedrockResponseError
from src.agent.state import (
    Assessment,
    EvidenceResponse,
    ExecutionDetails,
    Finding,
    InvestigationResult,
    KnowledgeDocument,
    Resource,
)
from src.agent.summary import BedrockInvestigationSummarizer


class StubLLM:
    def __init__(self, response):
        self.response = response
        self.payload = None

    def invoke_json(self, *, system_prompt, payload, output_model):
        self.payload = payload
        return output_model.model_validate(self.response)


def investigation():
    now = datetime.now(timezone.utc)
    resource = Resource(kind="Pod", namespace="online-boutique", name="frontend")
    evidence = EvidenceResponse(
        tool_name="get_pod_details",
        status="success",
        resource=resource,
        evidence={"phase": "Running"},
        source="kubernetes_api",
        collected_at=now,
        error=None,
    )
    fact = Finding(
        statement="The pod is running.",
        evidence_refs=[{"evidence_index": 0, "json_pointer": "/phase"}],
        knowledge_refs=[],
    )
    return InvestigationResult(
        incident_summary="Check the frontend.",
        affected_resource=resource,
        evidence=[evidence],
        knowledge_sources=[
            KnowledgeDocument(
                title="Guide", section="Logs", source="guide.md",
                metadata={}, content="Review container logs.",
            )
        ],
        assessment=Assessment(
            confirmed_facts=[fact], probable_causes=[], assumptions=[],
            missing_information=[], contradictions=[], recommendations=[],
            confidence="insufficient",
        ),
        human_review_required=True,
        execution=ExecutionDetails(
            started_at=now, completed_at=now, iterations=1, tool_calls=[], errors=[]
        ),
    )


def test_summarizer_preserves_original_citations_and_limits_input():
    llm = StubLLM({
        "evidence": [{
            "statement": "The pod is running.",
            "evidence_refs": [{"evidence_index": 0, "json_pointer": "/phase"}],
            "knowledge_refs": [],
        }],
        "knowledge": [{
            "statement": "Review container logs.",
            "evidence_refs": [],
            "knowledge_refs": [0],
        }],
    })

    summary = BedrockInvestigationSummarizer(llm)(investigation())

    assert summary.evidence[0].evidence_refs[0].json_pointer == "/phase"
    assert summary.knowledge[0].knowledge_refs == [0]
    assert "evidence" not in llm.payload


@pytest.mark.parametrize(
    "response",
    [
        {
            "evidence": [{
                "statement": "The pod is running.",
                "evidence_refs": [{"evidence_index": 0, "json_pointer": "/missing"}],
                "knowledge_refs": [],
            }],
            "knowledge": [],
        },
        {
            "evidence": [],
            "knowledge": [{
                "statement": "Review logs.",
                "evidence_refs": [],
                "knowledge_refs": [1],
            }],
        },
    ],
)
def test_summarizer_rejects_invalid_citations(response):
    with pytest.raises(InvalidBedrockResponseError):
        BedrockInvestigationSummarizer(StubLLM(response))(investigation())


@pytest.mark.parametrize("first_failure", ["schema", "citation"])
def test_summarizer_corrects_invalid_response_once(first_failure):
    class CorrectingLLM:
        def __init__(self):
            self.calls = 0

        def invoke_json(self, *, system_prompt, payload, output_model):
            self.calls += 1
            if self.calls == 1 and first_failure == "schema":
                raise BedrockSchemaValidationError("Invalid schema")
            return output_model.model_validate({
                "evidence": [{
                    "statement": "The pod is running.",
                    "evidence_refs": [{
                        "evidence_index": 0,
                        "json_pointer": "/missing" if self.calls == 1 else "/phase",
                    }],
                    "knowledge_refs": [],
                }],
                "knowledge": [],
            })

    llm = CorrectingLLM()
    summary = BedrockInvestigationSummarizer(llm)(investigation())

    assert llm.calls == 2
    assert summary.evidence[0].evidence_refs[0].json_pointer == "/phase"
