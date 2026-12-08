# Agentic AI for Infrastructure Incident Investigation

An Agentic AI application to assist infrastructure engineers with incident investigation through live infrastructure evidence collection, troubleshooting knowledge retrieval and root cause analysis.

## Initial POC

Kubernetes incident investigation using K3s on Ubuntu and Google Online Boutique.

## Architecture

- Python
- LangGraph
- AWS Bedrock (agent reasoning)
- Kubernetes Python Client
- RAG
- ChromaDB (local POC; Cosmos DB deferred)
- FastAPI

## Project Guidance

Read `AGENTS.md` before contributing.
See `src/agent/README.md` for Bedrock setup and agent usage.

Architecture and interface documentation is maintained under `docs/`.

## Streamlit Operations Assistant

The single-page UI accepts one natural-language infrastructure request. A
structured Bedrock classifier routes operational status requests directly to
bounded Kubernetes inventory collection or routes described faults to the
existing incident investigation, resource clarification, RAG, and analysis
flow. Ambiguous requests receive a clarification question. Operational status
requests do not invoke incident analysis or RAG. LangGraph remains the central
router/orchestrator; Kubernetes reads stay in the Python integration layer.

Configure `.env` at the repository root with the Bedrock variables documented
in `.env.example`. Configure Kubernetes access with the existing
`KUBECONFIG`/`KUBECONFIG_PATH` and `KUBERNETES_*` settings documented in
`src/tools/kubernetes/README.md`. The UI is restricted by the backend to the
`online-boutique` namespace.

From the repository root, install the existing module dependencies and the UI
dependency, then build the local Chroma index once:

```bash
python -m pip install -r src/agent/requirements.txt
python -m pip install -r src/rag/requirements.txt
python -m pip install -r src/tools/kubernetes/requirements.txt
python -m pip install -r src/ui/requirements.txt
python -m src.rag ingest
```

Start the application from the repository root:

```bash
streamlit run src/ui/streamlit_app.py
```

The entry point resolves the repository root relative to its own file, so
project imports also work when Streamlit is launched from a different working
directory.

Open the local URL printed by Streamlit (normally `http://localhost:8501`).
For persistent service deployment in the dedicated `/home/azureuser/app`
directory, see [deploy/README.md](deploy/README.md). The service binds port
8501 on all interfaces and starts automatically at boot.
Backend clients are cached for the Streamlit process; investigation results
are kept only in the current browser session and are not cached across runs.
Operational queries cover pod, deployment, node, resource-overview, and
cluster-health status. Namespaced resources remain limited to
`online-boutique`. Node health is cluster-scoped and requires the optional
minimal read-only role in
[deploy/kubernetes/agent-investigator-node-readonly-rbac.yaml](deploy/kubernetes/agent-investigator-node-readonly-rbac.yaml).
Without that role, node data is reported as unavailable and cluster health is
explicitly partial. Node capacity/allocatable values are not utilization
metrics. For incidents, if identification is ambiguous, the original
description and classification are retained while the user selects a
discovered pod/deployment or enters a name for read-only verification.
Classification and resource selection are provisional; the investigation
report is based on collected live evidence and still requires engineer review.
The **Recommendations** section shows supported actions with their citations.
If there is no supported recommendation, the report says so and lists any
available read-only checks separately under **Diagnostic Steps**.
Investigation reports include Bedrock-generated evidence and troubleshooting
knowledge summaries with citations, and retain source details in expandable
sections. Summary generation makes an additional Bedrock request when there
are confirmed facts or retrieved passages; if it fails, the investigation
report and source details remain available with a warning.
The UI retries the complete read-only investigation once after a Bedrock
response-validation failure or an unsupported diagnostic claim. A separate,
delayed retry is allowed for explicit Bedrock throttling, so the maximum is
three full attempts. If validation still fails, the app shows an
insufficient-evidence assessment or the resulting safe error.
The LangGraph backend does not currently expose per-stage progress events, so
the UI reports the overall running state rather than inventing stage updates.

Run the UI and backend tests without live AWS or Kubernetes calls:

```bash
LANGSMITH_TRACING=false python -m pytest -q src/ui/tests src/agent/tests src/rag/tests src/tools/kubernetes/tests
```

The first BGE model initialization may download model files when an incident
investigation actually performs RAG retrieval. Live Bedrock and Kubernetes
integration tests remain separately gated and require explicit opt-in.
Operational queries use the official Kubernetes Python client and do not read
Secrets or perform Kubernetes write operations.
