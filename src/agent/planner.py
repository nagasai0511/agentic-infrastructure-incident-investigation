"""Bedrock-backed planning callback for the LangGraph workflow."""

from collections.abc import Callable
import json
from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from .bedrock import BedrockLLM, InvalidBedrockResponseError
from .prompts import PLANNING_PROMPT
from .state import InvestigationState, ToolCall
from .tools import ToolRegistry


class PlannerResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    calls: list[dict[str, JsonValue]]


class BedrockPlanner:
    def __init__(
        self,
        llm: BedrockLLM,
        registry: ToolRegistry,
        *,
        max_calls: int,
    ) -> None:
        if type(max_calls) is not int or not 1 <= max_calls <= 20:
            raise ValueError("max_calls must be between 1 and 20")
        self._llm = llm
        self._registry = registry
        self._max_calls = max_calls

    def __call__(self, state: InvestigationState) -> list[ToolCall]:
        registered_tools = self._registry.registered_tools
        if not registered_tools:
            return []
        assessment = state["assessment"]
        payload: dict[str, Any] = {
            "incident_description": state["incident_description"],
            "approved_namespace": self._registry.approved_namespace,
            "affected_resource": state["affected_resource"],
            "registered_tools": registered_tools,
            "max_calls": self._max_calls,
            "iteration": state["iterations"],
            "previous_tool_calls": [
                {
                    "tool_name": call.tool_name,
                    "arguments": call.arguments,
                }
                for call in state["tool_calls"][-20:]
            ],
            "evidence": state["evidence"][-8:],
            "missing_information": (
                assessment.missing_information if assessment is not None else []
            ),
            "contradictions": (
                assessment.contradictions if assessment is not None else []
            ),
        }
        response = self._llm.invoke_json(
            system_prompt=PLANNING_PROMPT,
            payload=payload,
            output_model=PlannerResponse,
        )
        if len(response.calls) > self._max_calls:
            raise InvalidBedrockResponseError(
                "Bedrock planner exceeded the configured tool-call limit."
            )

        calls = []
        seen_calls = {
            json.dumps(
                {"tool_name": call.tool_name, "arguments": call.arguments},
                sort_keys=True,
                separators=(",", ":"),
            )
            for call in state["tool_calls"]
        }
        for item in response.calls:
            if set(item) != {"tool_name", "arguments"}:
                raise InvalidBedrockResponseError(
                    "Bedrock planner returned an invalid tool-call shape."
                )
            try:
                call = ToolCall.model_validate(item, extra="forbid")
                if call.tool_name not in registered_tools:
                    raise ValueError("Tool is not registered.")
                self._registry.validate_call(call)
                fingerprint = json.dumps(
                    {"tool_name": call.tool_name, "arguments": call.arguments},
                    sort_keys=True,
                    separators=(",", ":"),
                )
                if fingerprint in seen_calls:
                    raise ValueError("Tool call repeats an already completed request.")
            except (ValidationError, ValueError, KeyError) as exc:
                raise InvalidBedrockResponseError(
                    "Bedrock planner requested an invalid, repeated, or "
                    "unregistered tool call."
                ) from exc
            seen_calls.add(fingerprint)
            calls.append(call)
        return calls


PlannerCallback = Callable[[InvestigationState], list[ToolCall]]
