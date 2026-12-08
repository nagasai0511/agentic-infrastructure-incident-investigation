"""Focused tests for planner tool schemas and safe validation diagnostics."""

from datetime import datetime, timezone
import json
from types import SimpleNamespace

import pytest

from src.agent.bedrock import BedrockLLM, InvalidBedrockResponseError
from src.agent.planner import BedrockPlanner
from src.agent.state import InvestigationState
from src.agent.tools import ToolRegistry


class _SequenceModel:
    def __init__(self, responses):
        self.responses = list(responses)
        self.messages = []

    def invoke(self, messages):
        self.messages.append(messages)
        return SimpleNamespace(content=self.responses.pop(0))


def _state():
    return InvestigationState(
        incident_description="Pod incident-crashloop-test is restarting",
        affected_resource=None,
        evidence=[],
        knowledge_sources=[],
        retrieval_error=None,
        pending_tool_calls=[],
        assessment=None,
        iterations=0,
        started_at=datetime.now(timezone.utc),
        tool_calls=[],
        errors=[],
        result=None,
    )


def _plan(arguments):
    return json.dumps(
        {
            "calls": [
                {"tool_name": "get_container_logs", "arguments": arguments}
            ]
        }
    )


def _registry():
    return ToolRegistry(
        {"get_container_logs": lambda **_: {}},
        approved_namespace="online-boutique",
        max_log_lines=100,
    )


def test_planner_payload_includes_exact_required_tool_schema():
    model = _SequenceModel(
        [
            _plan(
                {
                    "namespace": "online-boutique",
                    "pod_name": "incident-crashloop-test",
                    "container_name": "test",
                    "tail_lines": 100,
                }
            )
        ]
    )
    planner = BedrockPlanner(BedrockLLM(model), _registry(), max_calls=2)

    planner(_state())

    request = json.loads(model.messages[0][1].content.split("\n", 1)[1])
    schema = request["registered_tool_schemas"]["get_container_logs"]
    assert schema["required"] == [
        "container_name",
        "namespace",
        "pod_name",
        "tail_lines",
    ]
    assert schema["properties"]["tail_lines"] == {
        "type": "integer",
        "minimum": 1,
        "maximum": 100,
    }
    assert schema["additionalProperties"] is False


def test_invalid_arguments_emit_safe_missing_field_diagnostic(caplog):
    valid_common = {
        "namespace": "online-boutique",
        "pod_name": "incident-crashloop-test",
        "container_name": "test",
    }
    model = _SequenceModel([_plan(valid_common), _plan(valid_common)])
    planner = BedrockPlanner(BedrockLLM(model), _registry(), max_calls=2)

    with pytest.raises(InvalidBedrockResponseError):
        planner(_state())

    events = [json.loads(record.getMessage()) for record in caplog.records]
    rejected = [event for event in events if event["event"] == "planner.plan_rejected"]
    corrected = [
        event for event in events if event["event"] == "planner.correction_rejected"
    ]
    assert rejected[0]["validation"]["code"] == "argument_names_mismatch"
    assert rejected[0]["validation"]["missing_argument_names"] == ["tail_lines"]
    assert corrected[0]["validation"]["missing_argument_names"] == ["tail_lines"]
    assert "Missing required argument names: tail_lines" in model.messages[1][0].content
    assert "incident-crashloop-test" not in json.dumps(rejected[0]["validation"])
