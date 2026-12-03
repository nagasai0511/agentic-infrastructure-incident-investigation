# Agent Orchestration — Module Instructions

Read the root `AGENTS.md`, `docs/architecture/solution-overview.md`, `docs/design/component-interactions.md` and `docs/design/evidence-contract.md` before implementation.

## Responsibility

Implement the central LangGraph investigation workflow.

## Requirements

- Use one central LangGraph workflow.
- Define shared state separately.
- Keep prompts separate from graph logic.
- Use registered tools only.
- Consume structured Kubernetes evidence.
- Support iterative evidence collection.
- Correlate live evidence with RAG results.
- Distinguish confirmed facts, probable causes and assumptions.
- Return structured investigation results.
- Handle missing, insufficient and contradictory evidence.
- Do not implement direct Kubernetes API access.
- Do not create additional independent agents without approval.

## Testing

Use mock Kubernetes tools initially. Include tests for workflow execution, evidence handling and investigation outcomes.