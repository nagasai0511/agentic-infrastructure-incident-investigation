"""Adapt local knowledge retrieval to the existing agent callback."""

from collections.abc import Callable
import re
from typing import Any

from chromadb.errors import ChromaError

from src.agent.nodes import KnowledgeRetrievalError
from src.agent.state import EvidenceResponse, InvestigationState, KnowledgeDocument

from .retrieval import retrieve
from .store import ChromaStore

_MAX_QUERY_CHARS = 4_000
_MAX_EVIDENCE_CHARS = 2_400
_MAX_EVIDENCE_RECORDS = 8
_LOG_SIGNAL = re.compile(
    r"\b(error|fail(?:ed|ure)?|denied|timeout|timed?\s*out|panic|oom|"
    r"refused|unavailable|not found|exception|crash|killed)\b",
    re.IGNORECASE,
)
_SECRET_ASSIGNMENT = re.compile(
    r"(?i)\b(password|passwd|token|secret|credential|api[_ -]?key|"
    r"authorization|access[_ -]?key|aws_secret_access_key|"
    r"aws_access_key_id|aws_session_token)\b\s*[:=]\s*(['\"]?)[^\s,;\"']+"
)
_BEARER = re.compile(r"(?i)\bBearer\s+[A-Za-z0-9._~+/=-]+")
_AWS_KEY = re.compile(r"\b(?:AKIA|ASIA|ABSK)[A-Z0-9/+=_-]{12,}\b")

_RELEVANT_KEYS = {
    "available_replicas",
    "container_name",
    "current_logs",
    "desired_replicas",
    "error",
    "exit_code",
    "image",
    "last_termination_state",
    "message",
    "node_name",
    "phase",
    "pod_name",
    "previous_logs",
    "reason",
    "ready_replicas",
    "restart_count",
    "signal",
    "status",
    "termination_reason",
    "type",
    "unavailable_replicas",
    "updated_replicas",
    "waiting_reason",
}
_NESTED_KEYS = {
    "conditions",
    "containers",
    "current_logs_error",
    "error",
    "evidence",
    "events",
    "last_termination_state",
    "previous_logs_error",
    "resources",
    "state",
    "terminated",
    "waiting",
}
_INCIDENT_CATEGORIES = (
    ("CrashLoopBackOff", re.compile(r"crash[\s-]?loop[\s-]?back[\s-]?off", re.I)),
    ("ImagePullBackOff", re.compile(r"image[\s-]?pull[\s-]?back[\s-]?off|errimagepull", re.I)),
    ("OOMKilled", re.compile(r"oom[\s-]?killed", re.I)),
    ("Pending Pod", re.compile(r"\bpending\b|failed[\s-]?scheduling|unschedulable", re.I)),
    (
        "Deployment Failure",
        re.compile(
            r"\bdeployment\b.{0,30}\b(fail|unavailable|rollout)\b"
            r"|progressdeadlineexceeded|replicafailure",
            re.I,
        ),
    ),
)


def _redact(value: str) -> str:
    value = _BEARER.sub("Bearer [REDACTED]", value)
    value = _AWS_KEY.sub("[REDACTED AWS KEY]", value)
    return _SECRET_ASSIGNMENT.sub(r"\1=[REDACTED]", value)


def _select_relevant(value: Any, *, budget: list[int], path: str = "") -> list[str]:
    selected: list[str] = []
    if budget[0] <= 0:
        return selected
    if isinstance(value, EvidenceResponse):
        value = value.model_dump(mode="json")
    if isinstance(value, dict):
        for key, child in list(value.items())[:50]:
            if budget[0] <= 0:
                break
            key_text = str(key)
            child_path = f"{path}.{key_text}" if path else key_text
            if key_text in {"current_logs", "previous_logs"} and isinstance(child, str):
                matches = [
                    line
                    for line in child.splitlines()
                    if _LOG_SIGNAL.search(line)
                ][-3:]
                if matches:
                    excerpt = _redact("\n".join(matches))[:500]
                    selected.append(f"{child_path}: {excerpt}")
                    budget[0] -= len(excerpt)
                continue
            if key_text in _RELEVANT_KEYS and isinstance(
                child, (str, int, float, bool)
            ):
                excerpt = _redact(str(child))[:400]
                selected.append(f"{child_path}: {excerpt}")
                budget[0] -= len(excerpt)
                continue
            if key_text in _NESTED_KEYS:
                selected.extend(
                    _select_relevant(child, budget=budget, path=child_path)
                )
    elif isinstance(value, list):
        for index, child in enumerate(value[:10]):
            if budget[0] <= 0:
                break
            selected.extend(
                _select_relevant(child, budget=budget, path=f"{path}[{index}]")
            )
    return selected


def build_retrieval_query(state: InvestigationState) -> str:
    """Build a bounded query from incident text and selected diagnostic evidence."""
    description = _redact(state["incident_description"].strip())[:1_200]
    evidence = state["evidence"][-_MAX_EVIDENCE_RECORDS:]
    budget = [_MAX_EVIDENCE_CHARS]
    snippets: list[str] = []
    for item in evidence:
        resource = item.resource
        header = (
            f"{item.tool_name} {resource.kind}/{resource.name} "
            f"status={item.status}"
        )
        details = _select_relevant(item, budget=budget)
        if details:
            snippets.append(header + ": " + "; ".join(details))
        if budget[0] <= 0:
            break
    context = " ".join(snippets)
    category_source = f"{description} {context}"
    categories = [
        name
        for name, pattern in _INCIDENT_CATEGORIES
        if pattern.search(category_source)
    ]
    query_parts = [f"Incident: {description}"]
    if categories:
        query_parts.append(f"Incident category: {', '.join(categories)}")
    if context:
        query_parts.append(f"Relevant Kubernetes evidence: {context}")
    return "\n".join(query_parts)[:_MAX_QUERY_CHARS]


def make_retriever(
    store: ChromaStore, *, limit: int = 5
) -> Callable[[InvestigationState], list[KnowledgeDocument]]:
    def retriever(state: InvestigationState) -> list[KnowledgeDocument]:
        try:
            passages = retrieve(store, build_retrieval_query(state), limit=limit)
        except (ChromaError, OSError, TimeoutError) as exc:
            raise KnowledgeRetrievalError("Local knowledge retrieval failed") from exc
        return [
            KnowledgeDocument(
                title=passage.title,
                section=passage.section,
                source=passage.source,
                content=passage.content,
                metadata={
                    "document_id": passage.document_id,
                    "issue_type": passage.issue_type,
                    "version": passage.version,
                    "platform": passage.platform,
                    "scope": passage.scope,
                    "content_type": passage.content_type,
                    "distance": passage.distance,
                    "distance_metric": "cosine",
                },
            )
            for passage in passages
        ]

    return retriever
