"""Bedrock-backed analyst callback for structured assessments."""

from typing import Any

from .bedrock import BedrockLLM
from .prompts import ANALYSIS_PROMPT
from .state import Assessment, InvestigationState


class BedrockAnalyst:
    def __init__(self, llm: BedrockLLM) -> None:
        self._llm = llm

    def __call__(self, state: InvestigationState) -> Assessment:
        payload: dict[str, Any] = {
            "incident_description": state["incident_description"],
            "affected_resource": state["affected_resource"],
            "evidence": state["evidence"][-12:],
            "knowledge_sources": state["knowledge_sources"][-8:],
            "tool_calls": state["tool_calls"][-12:],
            "retrieval_error": state["retrieval_error"],
        }
        return self._llm.invoke_json(
            system_prompt=ANALYSIS_PROMPT,
            payload=payload,
            output_model=Assessment,
        )
