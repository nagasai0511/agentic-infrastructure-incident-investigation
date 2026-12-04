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
`BEDROCK_API_KEY` and maps it at runtime to the AWS SDK's
`AWS_BEARER_TOKEN_BEDROCK`; alternatively use the normal AWS credential
provider chain (environment credentials, shared profiles, or workload
identity). Configured SDK credentials are not added to model prompts or
application error messages. `.env` is gitignored.

The Bedrock API key must be authorized for the selected model and region. Ensure
the AWS identity/key policy allows `bedrock:CallWithBearerToken` for API-key
authentication and `bedrock:InvokeModel` for the selected model or inference
profile. Model availability and supported inference settings vary by region and
model. `BEDROCK_ENDPOINT` is optional and must be an HTTPS Bedrock Runtime
endpoint compatible with the Converse API. Leave it unset to use the regional
default; the Bedrock Mantle endpoint is not compatible with this client.

The client uses `ChatBedrockConverse`, deterministic temperature by default,
configured maximum output tokens, request timeouts, and bounded SDK retries.
Responses are requested as JSON and strictly validated with the existing
Pydantic `ToolCall` and `Assessment` models; invalid output raises an error
rather than producing a success-shaped fallback. There is no Ollama/Gemini
provider or automatic provider fallback.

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

The local RAG module provides a `make_retriever` adapter for this callback
interface. See `src/rag/README.md` for index setup and limitations. The adapter
queries only the incident description and returns source metadata and cosine
distance. Live Kubernetes integrations remain a separate workstream.
