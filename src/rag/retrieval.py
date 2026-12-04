"""Structured retrieval results and ingestion entry point."""

from pathlib import Path

from .chunking import chunk_document
from .documents import load_documents
from .store import ChromaStore, RetrievedPassage


def ingest(directory: Path, store: ChromaStore) -> int:
    documents = load_documents(directory)
    chunks = [chunk for document in documents for chunk in chunk_document(document)]
    return store.sync(chunks)


def retrieve(store: ChromaStore, query: str, *, limit: int = 5) -> list[RetrievedPassage]:
    return store.search(query, limit=limit)
