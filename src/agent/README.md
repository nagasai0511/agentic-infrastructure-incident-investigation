# Agent workflow

This module provides one LangGraph investigation workflow. Planning, analysis,
knowledge retrieval, and registered evidence tools can be injected by the
caller. `build_bedrock_graph` supplies AWS Bedrock-backed planner and analyst
callbacks. The automated tests mock the model and tools; they require no AWS
credentials or live Kubernetes access.

## Setup and tests

From the repository root, create and activate a Python 3 virtual environment
(on Ubuntu, `python3-venv` may need to be installed first):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/agent/requirements.txt
LANGSMITH_TRACING=false python -m pytest -q src/agent/tests
```

## AWS Bedrock configuration

Copy `.env.example` to `.env` and set `AWS_REGION` and `BEDROCK_MODEL_ID` to
values available to your AWS account. The application loads the repository
root `.env` without overriding already-set process variables. It accepts
`AWS_BEARER_TOKEN_BEDROCK` directly or the compatibility alias
`BEDROCK_API_KEY`. If both are configured, `AWS_BEARER_TOKEN_BEDROCK` wins.
The key is held as a Pydantic `SecretStr` and passed to the installed
`ChatBedrockConverse` client; it is not copied into process environment,
prompts, or application error messages. Leave both bearer variables unset to
use the standard AWS credential provider chain (environment credentials,
`AWS_PROFILE`/shared profiles, or workload identity). Do not commit `.env`;
it is gitignored.

Configuration variables in `.env.example`:

- `AWS_REGION` (or `AWS_DEFAULT_REGION`) and `BEDROCK_MODEL_ID` are required.
- `BEDROCK_TEMPERATURE` defaults to `0`; valid range is 0–1.
- `BEDROCK_MAX_TOKENS` defaults to `2048`; it is capped at 8192 by this
  application and must also stay within the selected model's documented output
  limit.
- `BEDROCK_CONNECT_TIMEOUT_SECONDS` defaults to `10`;
  `BEDROCK_TIMEOUT_SECONDS` defaults to `60`; each is bounded to 1–300.
- `BEDROCK_MAX_RETRIES` defaults to `2` and is bounded to 0–5.
- `BEDROCK_ENDPOINT` is optional and must be an HTTPS Bedrock Runtime endpoint
  compatible with Converse. Leave it unset for the regional default; Bedrock
  Mantle endpoints are not compatible with `ChatBedrockConverse`.
- Set one of `BEDROCK_API_KEY` or `AWS_BEARER_TOKEN_BEDROCK` for bearer-token
  authentication, or neither to use the AWS SDK credential chain.

The API key must be authorized for the selected model and region. Ensure the
identity policy allows `bedrock:CallWithBearerToken` for API-key authentication
and `bedrock:InvokeModel` for the selected model or inference profile.
For the POC, `qwen.qwen3-32b-v1:0` is a tested option when available in the
configured Bedrock region. Model access and pricing depend on the AWS account
and region; set it explicitly in the deployed `.env`.

The client uses `ChatBedrockConverse`, deterministic temperature by default,
configured output limits, request timeouts, and bounded SDK retries. Responses
are parsed as JSON and validated against existing Pydantic schemas. Truncated,
malformed, incomplete, or out-of-range output fails explicitly rather than
producing a successful assessment. No other LLM provider
or automatic provider fallback is implemented.
The central assistant retries the full request once, after a five-second delay,
when Bedrock reports a retryable throttle. This applies to both new submissions
and clarified investigations; other invocation and validation failures remain
explicit.
The required output JSON schema is included in the trusted system message.
When an assessment response is invalid JSON or fails the `Assessment` schema,
the analyst makes one bounded correction attempt using only schema-known
top-level fields and error types; it never logs or resends the failed response
body. If the corrected response is still invalid, the investigation fails
explicitly. An otherwise valid assessment with an invalid evidence JSON
pointer, unsupported diagnostic claim, invalid recommendation citation, or
unsupported contradiction also receives one bounded correction attempt.
The model receives a bounded list of valid pointers for successful evidence
records. Pointer correction feedback identifies the failing section, item,
reference index, and pointer in the untrusted correction context, plus up to
five `suggested_pointers`: existing pointers from the same successful record
that end with the cited leaf key and contain the cited path segments in order
(for example `/containers/0/resources/limits/memory` for a guessed
`/containers/0/limits/memory`). Suggestions are hints only; the corrected
citation is validated again and nothing is substituted for the model. Missing
fields, malformed pointers, and out-of-range list pointers all use the same
single correction attempt; paths are never guessed or silently broadened to
whole-record citations. For an `OOMKilled` claim, correction guidance
specifically requests the exact valid pointer to the termination reason; an
exit code, restart count, or memory limit alone is not sufficient. If a
corrected diagnosis, recommendation, or contradiction remains unsupported, it
is omitted and the missing evidence is reported with low or insufficient
confidence. Unsupported diagnostic items are omitted individually so
independently supported findings remain; recommendations are cleared if no
supported probable cause remains. If a corrected finding, recommendation, or
contradiction still cites a pointer that does not exist, that whole item is
omitted (not just its citation), Missing Information records the omission,
confidence drops from `high` to `medium` (or becomes `insufficient` when no
probable cause remains), and the `assessment.invalid_pointer_items_omitted`
trace event records the section, item, evidence index, and structural pointer
of each omitted item. The investigation no longer fails because of a citation
path alone.
An out-of-range knowledge citation also receives one correction attempt; if
it remains invalid, the entire affected item is omitted, the omission is
reported, and confidence is reduced. Invalid summary schemas or citations
receive one correction attempt; if it fails, the report remains available with
its existing summary warning. Known incident types narrow the discovered
inventory by live symptom evidence before applying model size limits.
Unrelated resources therefore do not force clarification. If the matching
inventory still exceeds the candidate-count or payload limit, intake requests
user selection without sending a truncated subset to the model. An explicitly
identified pod or deployment first receives a targeted read-only verification.

To send a minimal connectivity request (no incident or cluster data) to AWS:

```bash
python -m src.agent.bedrock_check
```

This command makes a real Bedrock Converse API call. The model-backed graph
factory reuses one client for both callbacks:

```python
from src.agent.application import build_bedrock_graph
from src.agent.graph import investigate
from src.agent.tools import ToolRegistry
from src.rag.agent_adapter import make_retriever

# Supply approved read-only Kubernetes callables and an initialized local
# Chroma store from the application composition root.
registry = ToolRegistry(
    kubernetes_tools,
    approved_namespace="online-boutique",
    max_log_lines=200,
)
graph = build_bedrock_graph(
    registry=registry,
    retriever=make_retriever(chroma_store),
)
result = investigate(graph, incident_description="Describe the incident")
```

Bedrock receives the incident description, bounded evidence, and retrieved
passages. Secret-like fields and common credential patterns are redacted before
requests; this is a precaution, not a guarantee that arbitrary application
data contains no sensitive information. Review data-handling requirements
before using real incident content.

## Interface and behavior

Construct a `ToolRegistry` with trusted callables for the approved tools, an
explicit approved namespace (only `online-boutique` for the initial POC), and a
maximum number of log lines. Build the workflow with `build_graph`, providing
trusted planner, retriever, and analyst callables, plus positive iteration and
per-iteration tool-call limits. Call `investigate` with the compiled graph and
incident description. The tests provide complete mock usage examples.

The planner returns `ToolCall` objects; the registry validates the tool name,
namespace, arguments, and response against the Kubernetes evidence contract.
Bedrock receives exact JSON argument schemas for registered tools, including
required fields and configured log bounds. Planner rejection traces report
validation categories and argument names without recording argument values.
An invalid planner response receives one bounded correction attempt. Completed
calls proposed alongside new valid calls are logged and ignored without a
correction attempt; a plan containing only completed calls is corrected once.
Completed calls repeated in a corrected response are logged and ignored;
remaining calls are revalidated by the registry before any tool can execute.
The retriever returns `KnowledgeDocument` objects; this is a provisional
agent-facing shape that must be agreed with the RAG owner. The analyst returns
an `Assessment` with references into the current evidence and knowledge lists.
References and JSON pointers are validated, but structural validation cannot
prove that a statement is actually supported by its references. All results
require human review.

Missing, insufficient, and contradictory evidence triggers further planning
until the planner has no useful calls or the configured iteration limit is
reached. A result without a supported probable cause has insufficient confidence.
Retrieval timeouts, connection failures, and `KnowledgeRetrievalError` are
recorded as missing information while preserving existing evidence and any
previously retrieved knowledge. A later successful retrieval clears the current
gap but retains the error in execution history. Provider-specific retrieval
errors must be translated to `KnowledgeRetrievalError` by the retriever adapter.
Returned tool errors and timeouts are recorded; unexpected exceptions, invalid
requests, and malformed responses propagate explicitly. Tool
implementations must enforce their own API timeouts, output-size limits,
credential handling, and read-only namespace-scoped RBAC. The registry check
does not replace RBAC. The graph does not interrupt a blocking synchronous tool.

The prompts in `prompts.py` are used by the Bedrock planner and analyst.
Retrieved content and evidence are untrusted data, while injected Python
callables are trusted application code.
The registry restricts graph-selected tool calls; it is not a sandbox for
arbitrary Python callbacks. Real model, tool, and retrieval integrations need
contract agreement and integration testing before use.

## Request tracing

Each Streamlit submission and resource-clarification submission receives a
unique request ID, shown in the UI as **Trace ID**. Structured JSON log events
use the same `request_id` across intent classification, discovery, resource
verification, Bedrock calls, planner correction attempts, Kubernetes reads,
knowledge retrieval, assessment, and the final response or failure. Bedrock
events include an invocation ID, operation name, response schema, elapsed time,
payload and response SHA-256 fingerprints, and the AWS request ID when the
client exposes it. Schema validation events include safe top-level field names
and error types without logging response contents. Planner validation events
include bounded tool names and resource identifiers, argument names, and
validation categories plus an argument fingerprint, so invalid fields and
repeated completed calls can be compared with correction attempts without
logging argument values.

Prompts, model response bodies, container logs, and Kubernetes evidence bodies
are not written to trace logs. Use the trace ID and fingerprints to correlate
events without copying incident evidence into application logs. Secret-like
values are redacted from trace fields. On a systemd deployment, find one
request's events with:

```bash
sudo journalctl -u agentic-investigator.service -o cat | grep '"request_id":"TRACE_ID"'
```

For a foreground Streamlit process, search its terminal output for the same
`request_id` value.

## Description-only intake

The Streamlit composition root builds `BedrockIncidentIntake` through
`build_bedrock_intake`. It validates a structured Bedrock classification.
An unambiguous, high-confidence Pod or Deployment target whose exact name
appears in the description proceeds directly to read-only verification, without
inventory discovery or a second model selection call. Resource identity does
not require the reported symptom to be visible yet or the incident type to be
known. Names must match complete, case-sensitive resource-name tokens, not
prefixes of other resource names. If the classifier guesses a name that is
invalid or not explicitly present, intake discards that name, sets resource
confidence to low, and logs `intake.resource_name_rejected` without the rejected
name. It preserves incident classification and continues through discovery or
user clarification instead of failing the request.
If a name hint is present in the description but Kubernetes reports it missing,
intake also discards the hint and falls back to discovery. Permission failures,
timeouts and other verification errors are not treated as missing names.

Otherwise, intake discovers bounded pod/deployment summaries in the approved
namespace. A Pod/Deployment hint is retained independently from the resource
name and filters the candidate kinds. Medium-confidence incident categories
are retained for matching; low-confidence categories remain `Unknown / Other`.
Intake ranks the scoped candidates using directly relevant live symptom
evidence, name/label token overlap, and partial-token similarity. Image-pull
back-off and scheduling failures can both have Pending phase; container status
and conditions are supplied to model selection for disambiguation.

A high-confidence model selection of one resource with corroborating live
evidence proceeds automatically even when no name was provided. Model
selection considers the full ranked match set when it fits the payload limits.
If it does not fit, intake requests clarification rather than asking the model
to choose from a truncated set. When clarification is needed, the dropdown
offers at most five ranked suggestions and allows manual entry if none fit.
The UI shows each pod's phase, restart count and available
waiting/termination reason. If fewer candidates match but selection remains
uncertain, the UI offers the matching resources rather than unrelated healthy
ones. If nothing matches, intake requests the resource name or a more specific
description.

Both explicitly named and inferred resources are verified with an existing
read-only evidence tool immediately before `investigate` starts. The initial
named-resource check does not replace this execution-time verification;
resources can disappear between selection and investigation. Failed
execution-time verification stops the investigation with an explicit error.
The classification is passed to the existing graph as provisional context,
not as evidence. Discovery and clarification do not add tools to the model's
registered Kubernetes tool list.

The local RAG module provides a `make_retriever` adapter for this callback
interface. Its bounded query combines the incident description/category with
selected Kubernetes status, termination, event, and error details; it does not
embed an unrestricted cluster dump. See `src/rag/README.md` for index setup and
limitations. The adapter returns source metadata and cosine distance.

## Mock evaluation and live validation

Confidence is calibrated conservatively: a general missing-information item
alone caps `high` at `medium`, while contradictions, failed evidence tools, or
retrieval failures cap a supported diagnosis at `low`. An evidence tool that
returns `insufficient` is reported as missing information and caps `high` at
`medium`, but does not by itself force `low`. Without a supported probable
cause or successful live evidence, confidence is `insufficient`.
Assessment traces record both the model's confidence and the calibrated result.

The mocked suite covers the five incident scenarios, relevant tool selection,
iterative collection when information is missing, evidence references,
confidence/recommendation shape, contradictory evidence, and prompt-injection
handling. These checks do not call AWS:

```bash
LANGSMITH_TRACING=false python -m pytest -q src/agent/tests src/rag/tests
```

For a real AWS check, first configure `.env`, verify model availability,
permissions, and the selected model's output limit, then run either:

```bash
python -m src.agent.bedrock_check
```

or explicitly opt in to the minimal live pytest check:

```bash
RUN_BEDROCK_LIVE_TESTS=1 \
  LANGSMITH_TRACING=false \
  python -m pytest -q -m bedrock_live \
  src/agent/tests/test_bedrock_live.py::test_bedrock_converse_live_connectivity
```

Both commands send a small prompt to AWS Bedrock. Do not run them with incident
or cluster content unless that data transfer is approved.

To exercise real Bedrock planning and analysis with synthetic ImagePullBackOff
pod/event evidence and a fixed knowledge passage, without cluster access:

```bash
RUN_BEDROCK_LIVE_TESTS=1 LANGSMITH_TRACING=false \
  python -m pytest -vv -rP --log-level=INFO \
  src/agent/tests/test_bedrock_live.py::test_bedrock_live_image_pull_investigation
```

This evaluation logs the structured investigation result and checks tool
selection, a manifest/tag-related cause supported by event evidence, and an
image-related recommendation. It permits at most two planning/analysis rounds
and disables SDK retries. It incurs AWS charges and is not a general reasoning
quality benchmark; model phrasing and outcomes may vary.
Live attempts have exposed schema and citation-format failures that mocked
responses do not exercise. Schema and citation guidance is explicit, but a
model can still return invalid references; those fail the evaluation rather
than being accepted as a successful investigation.

Known limitations: the mocked evaluation validates contracts and selected
Kubernetes diagnostic claims but cannot prove general semantic entailment or
root-cause accuracy. References are structurally checked and diagnostic
markers are checked against cited fields; engineers must review conclusions.
The workflow always requires human review. Live Bedrock behavior depends on
model capabilities, model access, region, account policy, and credentials.
Graph integration also requires an approved `ToolRegistry` and initialized
local Chroma retriever supplied by the application composition root.
