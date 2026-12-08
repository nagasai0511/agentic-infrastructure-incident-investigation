"""Bedrock-backed planning callback for the LangGraph workflow."""

from collections.abc import Callable
import json
import logging
from typing import Any

from pydantic import BaseModel, ConfigDict, JsonValue, ValidationError

from .bedrock import BedrockLLM, InvalidBedrockResponseError
from .prompts import PLANNING_PROMPT
from .state import InvestigationState, ToolCall
from .tracing import fingerprint, operation_scope, trace_event
from .tools import ToolRegistry

LOGGER = logging.getLogger(__name__)


class _PlannerCallValidationError(InvalidBedrockResponseError):
    """Planner validation failure with safe, structured diagnostics."""

    def __init__(self, message: str, *, diagnostic: dict[str, Any]) -> None:
        super().__init__(message)
        self.diagnostic = diagnostic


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
            "registered_tool_schemas": self._registry.registered_tool_schemas,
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
        with operation_scope(f"planner_iteration_{state['iterations'] + 1}"):
            response = self._llm.invoke_json(
                system_prompt=PLANNING_PROMPT,
                payload=payload,
                output_model=PlannerResponse,
            )
        try:
            calls = self._validate_calls(response, state, registered_tools)
            trace_event(
                "planner.plan_validated",
                iteration=state["iterations"] + 1,
                calls=self._call_summaries(calls),
            )
            return calls
        except InvalidBedrockResponseError as exc:
            trace_event(
                "planner.plan_rejected",
                level=40,
                iteration=state["iterations"] + 1,
                failure_type=type(exc).__name__,
                failure_detail=str(exc)[:300],
                validation=getattr(exc, "diagnostic", {"code": "invalid_plan"}),
                proposed_calls=self._raw_call_summaries(response.calls),
            )
            correction_prompt = (
                PLANNING_PROMPT
                + "\nYour previous plan failed validation: "
                + f"{exc} The untrusted correction_context contains the failed plan. "
                "Return a corrected plan using only registered tools and valid "
                "arguments in the approved namespace. Do not repeat any call in "
                "previous_tool_calls. If no uncompleted read-only call can help, "
                "return an empty calls list."
            )
            with operation_scope(f"planner_correction_iteration_{state['iterations'] + 1}"):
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
                calls = self._validate_calls(response, state, registered_tools)
                trace_event(
                    "planner.correction_validated",
                    iteration=state["iterations"] + 1,
                    calls=self._call_summaries(calls),
                )
                return calls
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
                        calls = self._validate_calls(
                            response.model_copy(update={"calls": filtered_calls}),
                            state,
                            registered_tools,
                        )
                        trace_event(
                            "planner.correction_validated",
                            iteration=state["iterations"] + 1,
                            calls=self._call_summaries(calls),
                        )
                        return calls
                    except InvalidBedrockResponseError as final_error:
                        trace_event(
                            "planner.correction_rejected",
                            level=40,
                            iteration=state["iterations"] + 1,
                            failure_type=type(final_error).__name__,
                            failure_detail=str(final_error)[:300],
                            validation=getattr(
                                final_error, "diagnostic", {"code": "invalid_plan"}
                            ),
                            proposed_calls=self._raw_call_summaries(response.calls),
                        )
                        raise InvalidBedrockResponseError(
                            "Bedrock planner returned an invalid tool call after one "
                            f"correction attempt ({final_error})"
                        ) from final_error
                trace_event(
                    "planner.correction_rejected",
                    level=40,
                    iteration=state["iterations"] + 1,
                    failure_type=type(retry_error).__name__,
                    failure_detail=str(retry_error)[:300],
                    validation=getattr(
                        retry_error, "diagnostic", {"code": "invalid_plan"}
                    ),
                    proposed_calls=self._raw_call_summaries(response.calls),
                )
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

    @staticmethod
    def _raw_call_summaries(calls: list[dict[str, JsonValue]]) -> list[dict[str, Any]]:
        summaries = []
        for item in calls[:20]:
            tool_name = item.get("tool_name")
            arguments = item.get("arguments")
            arguments = arguments if isinstance(arguments, dict) else {}
            canonical = json.dumps(item, sort_keys=True, separators=(",", ":"))
            summaries.append(
                {
                    "tool_name": tool_name if isinstance(tool_name, str) else "invalid",
                    "namespace": arguments.get("namespace"),
                    "resource_name": arguments.get("pod_name")
                    or arguments.get("deployment_name"),
                    "container_name": arguments.get("container_name"),
                    "arguments_sha256": fingerprint(canonical),
                }
            )
        return summaries

    @classmethod
    def _call_summaries(cls, calls: list[ToolCall]) -> list[dict[str, Any]]:
        return cls._raw_call_summaries(
            [
                {
                    "tool_name": call.tool_name,
                    "arguments": call.arguments,
                }
                for call in calls
            ]
        )

    def _validate_calls(
        self,
        response: PlannerResponse,
        state: InvestigationState,
        registered_tools: dict[str, tuple[str, ...]],
    ) -> list[ToolCall]:
        if len(response.calls) > self._max_calls:
            raise _PlannerCallValidationError(
                "Bedrock planner exceeded the configured tool-call limit.",
                diagnostic={"code": "call_limit_exceeded"},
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
                raise _PlannerCallValidationError(
                    "Bedrock planner returned an invalid tool-call shape.",
                    diagnostic={
                        "code": "invalid_tool_call_shape",
                        "provided_fields": sorted(str(key) for key in item)[:20],
                    },
                )
            tool_name = item.get("tool_name")
            arguments = item.get("arguments")
            argument_names = (
                sorted(str(key) for key in arguments)[:20]
                if isinstance(arguments, dict)
                else []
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
                diagnostic: dict[str, Any] = {
                    "tool_name": tool_name if isinstance(tool_name, str) else "invalid",
                    "provided_argument_names": argument_names,
                }
                if (
                    isinstance(exc, ValueError)
                    and str(exc) == "Tool is not registered."
                ):
                    detail = "an unregistered tool"
                    diagnostic["code"] = "unregistered_tool"
                elif isinstance(exc, ValueError) and str(exc).startswith(
                    "Tool call repeats"
                ):
                    detail = "a repeated completed tool call"
                    diagnostic["code"] = "repeated_completed_call"
                elif isinstance(exc, ValueError) and "approved namespace" in str(exc):
                    detail = "a call outside the approved namespace"
                    diagnostic["code"] = "namespace_not_approved"
                elif isinstance(exc, ValueError) and str(exc).startswith(
                    "Invalid arguments for "
                ):
                    detail = "an invalid argument set"
                    expected = registered_tools.get(str(tool_name), ())
                    diagnostic.update(
                        {
                            "code": "argument_names_mismatch",
                            "required_argument_names": list(expected),
                            "missing_argument_names": sorted(
                                set(expected) - set(argument_names)
                            ),
                            "unexpected_argument_names": sorted(
                                set(argument_names) - set(expected)
                            ),
                        }
                    )
                elif (
                    isinstance(exc, ValueError)
                    and str(exc) == "Invalid container_name"
                ):
                    detail = "an invalid container_name"
                    diagnostic["code"] = "invalid_container_name"
                elif isinstance(exc, ValueError) and "tail_lines" in str(exc):
                    detail = "an invalid tail_lines value"
                    diagnostic["code"] = "invalid_tail_lines"
                else:
                    detail = "an invalid tool call or argument"
                    diagnostic["code"] = (
                        "invalid_tool_schema" if isinstance(exc, ValidationError)
                        else "invalid_argument_value"
                    )
                message = f"Bedrock planner requested {detail}."
                if diagnostic["code"] == "argument_names_mismatch":
                    missing = diagnostic["missing_argument_names"]
                    unexpected = diagnostic["unexpected_argument_names"]
                    message += (
                        " Missing required argument names: "
                        f"{', '.join(missing) or 'none'}."
                        " Unexpected argument names: "
                        f"{', '.join(unexpected) or 'none'}."
                    )
                elif diagnostic["code"] in {
                    "invalid_container_name",
                    "invalid_tail_lines",
                }:
                    message += f" Validation failed for {diagnostic['code']} target."
                raise _PlannerCallValidationError(
                    message,
                    diagnostic=diagnostic,
                ) from exc
            seen_calls.add(fingerprint)
            calls.append(call)
        return calls


PlannerCallback = Callable[[InvestigationState], list[ToolCall]]
