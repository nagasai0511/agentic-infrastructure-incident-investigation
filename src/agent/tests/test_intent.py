import pytest

from src.agent.intent import IntentClassifier


class StubLLM:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def invoke_json(self, *, system_prompt, payload, output_model):
        self.calls.append((system_prompt, payload, output_model))
        return output_model.model_validate(self.response)


def answer(
    intent="POD_STATUS",
    *,
    resource_kind="Pod",
    resource_name=None,
    namespace=None,
    confidence="high",
    filters=None,
    question=None,
):
    return {
        "intent": intent,
        "resource_kind": resource_kind,
        "resource_name": resource_name,
        "namespace": namespace,
        "requested_information": ["phase", "readiness"],
        "filters": filters or {},
        "confidence": confidence,
        "rationale": "The user requests current status.",
        "clarification_question": question,
    }


@pytest.mark.parametrize(
    ("text", "intent_value"),
    [
        ("Review status for all the pods in our nodes.", "POD_STATUS"),
        ("Show deployment statuses.", "DEPLOYMENT_STATUS"),
        ("Check overall cluster health.", "CLUSTER_HEALTH"),
        ("The frontend pod is repeatedly restarting.", "INCIDENT_INVESTIGATION"),
    ],
)
def test_classifies_operational_and_incident_intents(text, intent_value):
    classifier = IntentClassifier(StubLLM(answer(intent=intent_value)))

    result = classifier.classify(text)

    assert result.intent == intent_value
    assert result.confidence == "high"


def test_explicit_node_and_phase_filters_are_validated_and_preserved():
    classifier = IntentClassifier(
        StubLLM(
            answer(
                filters={
                    "node_name": "worker-1",
                    "pod_phase": "Pending",
                    "minimum_restarts": 3,
                }
            )
        )
    )

    result = classifier.classify("Show Pending pods on worker-1 with 3 restarts.")

    assert result.filters.node_name == "worker-1"
    assert result.filters.pod_phase == "Pending"
    assert result.filters.minimum_restarts == 3


@pytest.mark.parametrize(
    ("text", "response", "question"),
    [
        (
            "Show pods in default.",
            answer(namespace="default"),
            "only read namespaced resources",
        ),
        (
            "Show pods.",
            answer(resource_name="frontend-123"),
            "verify the resource name",
        ),
        (
            "Show pods on worker-1.",
            answer(filters={"node_name": "other-node"}),
            "verify the node name",
        ),
        (
            "Can you check this?",
            answer(intent="UNKNOWN", confidence="low", question="Which status?"),
            "Which status?",
        ),
    ],
)
def test_ambiguous_or_out_of_scope_requests_become_clarifications(
    text, response, question
):
    result = IntentClassifier(StubLLM(response)).classify(text)

    assert result.intent == "UNKNOWN"
    assert question in result.clarification_question


def test_invalid_filter_shape_is_not_accepted():
    classifier = IntentClassifier(
        StubLLM(answer(filters={"arbitrary_field_selector": "anything"}))
    )

    result = classifier.classify("Show all pods.")

    assert result.intent == "UNKNOWN"
    assert result.clarification_question
