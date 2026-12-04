"""Persistent Chroma collection for the local knowledge base."""

from dataclasses import dataclass
from pathlib import Path

import chromadb
from chromadb.config import Settings

from .chunking import Chunk
from .embeddings import Embedder

COLLECTION_NAME = "kubernetes_incident_guides"


@dataclass(frozen=True)
class RetrievedPassage:
    content: str
    title: str
    section: str
    source: str
    document_id: str
    issue_type: str
    version: str
    platform: str
    scope: str
    content_type: str
    distance: float


class ChromaStore:
    def __init__(self, path: Path, embedder: Embedder, *, create: bool = False) -> None:
        self._embedder = embedder
        self._client = chromadb.PersistentClient(
            path=str(path), settings=Settings(anonymized_telemetry=False)
        )
        expected = {
            "hnsw:space": "cosine",
            "embedding_model": embedder.model_id,
            "embedding_dimensions": embedder.dimensions,
        }
        if create:
            self._collection = self._client.get_or_create_collection(
                name=COLLECTION_NAME, metadata=expected, embedding_function=None
            )
        else:
            self._collection = self._client.get_collection(
                name=COLLECTION_NAME, embedding_function=None
            )
        metadata = self._collection.metadata or {}
        if any(metadata.get(key) != value for key, value in expected.items()):
            raise ValueError("Existing collection has incompatible embedding settings")

    def sync(self, chunks: list[Chunk]) -> int:
        if not chunks:
            raise ValueError("Cannot replace the knowledge base with no chunks")
        ids = [chunk.chunk_id for chunk in chunks]
        if len(set(ids)) != len(ids):
            raise ValueError("Duplicate chunk IDs")
        vectors = self._embedder.embed_documents([chunk.content for chunk in chunks])
        if len(vectors) != len(chunks) or any(
            len(vector) != self._embedder.dimensions for vector in vectors
        ):
            raise ValueError("Invalid document embeddings")
        old_ids = set(self._collection.get(include=[])["ids"])
        batch_size = self._client.get_max_batch_size()
        for start in range(0, len(chunks), batch_size):
            batch = chunks[start : start + batch_size]
            self._collection.upsert(
                ids=ids[start : start + batch_size],
                embeddings=vectors[start : start + batch_size],
                documents=[chunk.content for chunk in batch],
                metadatas=[
                    {
                        "document_id": chunk.document_id,
                        "title": chunk.title,
                        "issue_type": chunk.issue_type,
                        "version": chunk.version,
                        "source": chunk.source,
                        "section": chunk.section,
                        "platform": chunk.platform,
                        "scope": chunk.scope,
                        "content_type": chunk.content_type,
                    }
                    for chunk in batch
                ],
            )
        stale = old_ids - set(ids)
        if stale:
            self._collection.delete(ids=sorted(stale))
        return len(chunks)

    def search(self, query: str, *, limit: int = 5) -> list[RetrievedPassage]:
        if not query.strip():
            raise ValueError("Query must not be empty")
        if type(limit) is not int or not 1 <= limit <= 20:
            raise ValueError("limit must be between 1 and 20")
        count = self._collection.count()
        if not count:
            return []
        vector = self._embedder.embed_query(query)
        if len(vector) != self._embedder.dimensions:
            raise ValueError("Invalid query embedding dimensions")
        result = self._collection.query(
            query_embeddings=[vector],
            n_results=min(limit, count),
            include=["documents", "metadatas", "distances"],
        )
        documents = result["documents"]
        metadatas = result["metadatas"]
        distances = result["distances"]
        if documents is None or metadatas is None or distances is None:
            raise ValueError("Chroma returned incomplete search results")
        passages = []
        keys = (
            "title", "section", "source", "document_id", "issue_type", "version",
            "platform", "scope", "content_type",
        )
        for content, metadata, distance in zip(
            documents[0], metadatas[0], distances[0], strict=True
        ):
            if metadata is None or any(
                not isinstance(metadata.get(key), str) for key in keys
            ):
                raise ValueError("Chroma returned invalid passage metadata")
            passages.append(
                RetrievedPassage(
                    content=content,
                    title=str(metadata["title"]),
                    section=str(metadata["section"]),
                    source=str(metadata["source"]),
                    document_id=str(metadata["document_id"]),
                    issue_type=str(metadata["issue_type"]),
                    version=str(metadata["version"]),
                    platform=str(metadata["platform"]),
                    scope=str(metadata["scope"]),
                    content_type=str(metadata["content_type"]),
                    distance=float(distance),
                )
            )
        return passages
