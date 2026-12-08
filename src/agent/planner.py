"""Bedrock-backed planning callback for the LangGraph workflow."""

from collections.abc import Callable
import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from .bedrock import BedrockLLM, InvalidBedrockResponseError
from .prompts import PLANNING_PROMPT
from .state import InvestigationState, ToolCall
from .tools import ToolRegistry

LOGGER = logging.getLogger(__name__)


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
            "incident_classification": state.get("incident_classification"),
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
        try:
            return self._validate_calls(response, state, registered_tools)
        except InvalidBedrockResponseError as exc:
            correction_prompt = (
                PLANNING_PROMPT
                + "\nYour previous plan failed validation: "
                + f"{exc} The untrusted correction_context contains the failed plan. "
                "Return a corrected plan using only registered tools and valid "
                "arguments in the approved namespace. Do not repeat any call in "
                "previous_tool_calls. If no uncompleted read-only call can help, "
                "return an empty calls list."
            )
            response = self._llm.invoke_json(
                system_prompt=correction_prompt,
                payload={
                    **payload,
                    "correction_context": {
                        "validation_error": str(exc),
                        "failed_plan": response.model_dump(mode="json"),
                    },
                },
                output_model=PlannerResponse,
            )
            try:
                return self._validate_calls(response, state, registered_tools)
            except InvalidBedrockResponseError as retry_error:
                if "repeated completed tool call" in str(retry_error):
                    filtered_calls = self._drop_repeated_calls(
                        response.calls,
                        state,
                    )
                    dropped_count = len(response.calls) - len(filtered_calls)
                    LOGGER.warning(
                        "Dropped %d repeated planner call(s) after correction.",
                        dropped_count,
                    )
                    try:
                        return self._validate_calls(
                            response.model_copy(update={"calls": filtered_calls}),
                            state,
                            registered_tools,
                        )
                    except InvalidBedrockResponseError as final_error:
                        raise InvalidBedrockResponseError(
                            "Bedrock planner returned an invalid tool call after one "
                            f"correction attempt ({final_error})"
                        ) from final_error
                raise InvalidBedrockResponseError(
                    "Bedrock planner returned an invalid tool call after one "
                    f"correction attempt ({retry_error})"
                ) from retry_error

    @staticmethod
    def _drop_repeated_calls(
        planned_calls: list[dict[str, JsonValue]],
        state: InvestigationState,
    ) -> list[dict[str, JsonValue]]:
        """Drop duplicate requests while leaving every other call for validation."""
        seen_calls = {
            json.dumps(
                {"tool_name": call.tool_name, "arguments": call.arguments},
                sort_keys=True,
                separators=(",", ":"),
            )
            for call in state["tool_calls"]
        }
        filtered_calls = []
        for item in planned_calls:
            try:
                call = ToolCall.model_validate(item, extra="forbid")
            except ValidationError:
                filtered_calls.append(item)
                continue
            fingerprint = json.dumps(
                {"tool_name": call.tool_name, "arguments": call.arguments},
                sort_keys=True,
                separators=(",", ":"),
            )
            if fingerprint not in seen_calls:
                filtered_calls.append(item)
                seen_calls.add(fingerprint)
        return filtered_calls

    def _validate_calls(
        self,
        response: PlannerResponse,
        state: InvestigationState,
        registered_tools: dict[str, tuple[str, ...]],
    ) -> list[ToolCall]:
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
                if isinstance(exc, ValueError) and str(exc) == "Tool is not registered.":
                    detail = "an unregistered tool"
                elif isinstance(exc, ValueError) and str(exc).startswith(
                    "Tool call repeats"
                ):
                    detail = "a repeated completed tool call"
                elif isinstance(exc, ValueError) and "approved namespace" in str(exc):
                    detail = "a call outside the approved namespace"
                else:
                    detail = "an invalid tool call or argument"
                raise InvalidBedrockResponseError(
                    f"Bedrock planner requested {detail}."
                ) from exc
            seen_calls.add(fingerprint)
            calls.append(call)
        return calls


PlannerCallback = Callable[[InvestigationState], list[ToolCall]]
