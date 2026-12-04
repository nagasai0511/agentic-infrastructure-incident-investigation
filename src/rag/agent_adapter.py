"""Adapt local knowledge retrieval to the existing agent callback."""

from collections.abc import Callable

from chromadb.errors import ChromaError

from src.agent.nodes import KnowledgeRetrievalError
from src.agent.state import InvestigationState, KnowledgeDocument

from .retrieval import retrieve
from .store import ChromaStore


def make_retriever(
    store: ChromaStore, *, limit: int = 5
) -> Callable[[InvestigationState], list[KnowledgeDocument]]:
    def retriever(state: InvestigationState) -> list[KnowledgeDocument]:
        try:
            passages = retrieve(store, state["incident_description"], limit=limit)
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
