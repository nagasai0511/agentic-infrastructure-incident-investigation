# Agent workflow

This module provides one LangGraph investigation skeleton. Planning, analysis,
knowledge retrieval, and the registered evidence tools are injected by the
caller. The tests use mock implementations and require neither Kubernetes nor
a vector database. There is no model integration, live Kubernetes access, or
RAG implementation in this module.

## Setup and tests

From the repository root, create and activate a Python 3 virtual environment
(on Ubuntu, `python3-venv` may need to be installed first):

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r src/agent/requirements.txt
LANGSMITH_TRACING=false python -m pytest -q src/agent/tests
```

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

The prompts in `prompts.py` are instructions for a future model adapter; no
model is invoked or configured here. Retrieved content and evidence are
untrusted data, while injected Python callables are trusted application code.
The registry restricts graph-selected tool calls; it is not a sandbox for
arbitrary Python callbacks. Real model, tool, and retrieval integrations need
contract agreement and integration testing before use.

The local RAG module provides a `make_retriever` adapter for this callback
interface. See `src/rag/README.md` for index setup and limitations. The adapter
queries only the incident description and returns source metadata and cosine
distance; the model-backed analyst and live Kubernetes integrations remain
unimplemented.
