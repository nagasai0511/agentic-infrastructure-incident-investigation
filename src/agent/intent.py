"""Structured intent classification for infrastructure assistant requests."""

from __future__ import annotations

import re

from pydantic import BaseModel, ConfigDict

from .bedrock import BedrockLLM
from .prompts import INTENT_CLASSIFICATION_PROMPT
from .state import IntentClassification
from .tracing import operation_scope, trace_event

_RESOURCE_NAME = re.compile(r"^[a-z0-9](?:[-a-z0-9.]*[a-z0-9])?$")
_ALLOWED_NAMESPACE = "online-boutique"


class IntentResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: str
    resource_kind: str
    resource_name: str | None
    namespace: str | None
    requested_information: list[str]
    filters: dict[str, object]
    confidence: str
    rationale: str
    clarification_question: str | None


class IntentClassifier:
    """Classify a request without allowing model output to widen API scope."""

    def __init__(self, llm: BedrockLLM) -> None:
        self._llm = llm

    def classify(self, description: str) -> IntentClassification:
        if not isinstance(description, str) or not description.strip():
            raise ValueError("Enter an infrastructure operations description.")

        with operation_scope("intent_classification"):
            response = self._llm.invoke_json(
                system_prompt=INTENT_CLASSIFICATION_PROMPT,
                payload={"description": description.strip()[:4_000]},
                output_model=IntentResponse,
            )
        values = response.model_dump()
        try:
            classification = IntentClassification.model_validate(values)
        except ValueError:
            return self._unknown(
                "I could not confidently determine whether this is a status request "
                "or an incident investigation. Please clarify what you want checked."
            )

        if classification.namespace not in {None, _ALLOWED_NAMESPACE}:
            return self._unknown(
                "This assistant can only read namespaced resources in "
                f"{_ALLOWED_NAMESPACE}. Please ask about that namespace."
            )
        if classification.resource_name is not None and (
            not _RESOURCE_NAME.fullmatch(classification.resource_name)
            or classification.resource_name.casefold()
            not in description.casefold()
        ):
            return self._unknown(
                "I could not verify the resource name from your description. "
                "Please clarify the resource you mean."
            )
        if classification.filters.node_name is not None and (
            not _RESOURCE_NAME.fullmatch(classification.filters.node_name)
            or classification.filters.node_name.casefold() not in description.casefold()
        ):
            return self._unknown(
                "I could not verify the node name from your description. "
                "Please clarify which node you mean."
            )
        if classification.confidence != "high":
            question = classification.clarification_question
            return self._unknown(
                question
                if question and len(question) <= 300
                else "Do you want a live status report or an investigation of a specific incident?"
            )
        classification.rationale = classification.rationale[:500]
        classification.requested_information = [
            item[:100] for item in classification.requested_information[:10]
        ]
        trace_event(
            "intent.classification_completed",
            intent=classification.intent,
            confidence=classification.confidence,
            resource_kind=classification.resource_kind,
            resource_name=classification.resource_name,
            namespace=classification.namespace,
        )
        return classification

    @staticmethod
    def _unknown(question: str) -> IntentClassification:
        return IntentClassification(
            intent="UNKNOWN",
            resource_kind="Unknown",
            resource_name=None,
            namespace=None,
            requested_information=[],
            filters={},
            confidence="low",
            rationale="The request could not be routed confidently.",
            clarification_question=question,
        )
