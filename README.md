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

The request form also supports a Jira Service Management issue-key mode for
Atlassian Cloud `SUP` issues. To use it, configure `JIRA_BASE_URL`,
`JIRA_EMAIL`, and `JIRA_API_TOKEN` in the protected `.env` file. The Jira
account must have view-only access to the project and issue attachments. The
application makes read-only GET requests and never updates Jira issues. Only
plain-text `.txt`, `.log`, `.md`, `.csv`, `.json`, `.yaml`, and `.yml`
attachments are analyzed; limits are five files, 1 MiB per file, and 5 MiB
total. See [src/integrations/README.md](src/integrations/README.md) for
configuration and security details.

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
The assistant retries the complete read-only request once after a delay for an
explicit retryable Bedrock throttle. Individual assessment and summary
validation failures may receive one correction attempt; other failures remain
visible. When the discovered inventory is too large for safe model selection,
the user selects a resource rather than relying on an incomplete inventory.
The LangGraph backend does not currently expose per-stage progress events, so
the UI reports the overall running state rather than inventing stage updates.

### Dashboard layout

The UI is a dark dashboard. `.streamlit/config.toml` sets the dark theme, and
[src/ui/theme.py](src/ui/theme.py) holds the static CSS and SVG artwork injected
with `st.markdown(..., unsafe_allow_html=True)`; no new framework is used. The
theme module contains trusted constants only, and every cluster-, user- or
model-derived value placed in raw HTML goes through `html.escape`.

To check the clarification form in a browser, choose a **Discovered resources**
entry and switch **Manual resource type** to **Deployment**. Before submitting,
both closed dropdowns should show their selected labels; only **Continue
investigation** should look like a blue action button within that form.

- **Sidebar:** the *New Investigation* button clears the current request;
  *Recent Activity* lists the last five completed requests (type and relative
  time); *Evidence Collected* shows the successful/total evidence count and the
  tools that ran, followed by *Resource Info* when a live-verified affected
  resource is available. Resource Info is not an evidence record and is not
  included in the evidence count. Recent Activity is kept only in the current
  browser session, records metadata only, and is not persisted. The request
  trace ID remains at the bottom for troubleshooting, although it is not shown
  in the reference screenshot. The sidebar collapses with Streamlit's native
  control.
- **Connection indicator:** "Connected to Kubernetes" is shown only after live
  evidence was actually collected successfully. After a Kubernetes access
  failure it shows "Kubernetes unavailable", and "Kubernetes not checked yet"
  before any request, so it never asserts connectivity that was not observed.
- **Report:** an *Investigation Complete* banner with the assessment confidence,
  then cards for the incident summary (resource, namespace, issue, and restarts
  or replicas taken from collected evidence, otherwise "Unavailable"), root
  cause, confirmed facts, recommendations and missing information. A
  contradictions card appears only when contradictions were found. Evidence
  Details and Knowledge References are collapsed expanders; citations for
  report statements are listed in the relevant expander rather than beside
  report-card bullets. Evidence counts are dynamic (the reference screenshot's
  sample shows four records; a typical live pod investigation may collect
  three). The connection state is based on collected evidence, and the
  contradictions card is conditional, so those areas may differ from the
  sample screenshot. Streamlit controls the expander chevron placement.

Run the UI and backend tests without live AWS or Kubernetes calls:

```bash
LANGSMITH_TRACING=false python -m pytest -q src/ui/tests src/agent/tests src/rag/tests src/tools/kubernetes/tests src/integrations/tests
```

The first BGE model initialization may download model files when an incident
investigation actually performs RAG retrieval. Live Bedrock and Kubernetes
integration tests remain separately gated and require explicit opt-in.
Operational queries use the official Kubernetes Python client and do not read
Secrets or perform Kubernetes write operations.
