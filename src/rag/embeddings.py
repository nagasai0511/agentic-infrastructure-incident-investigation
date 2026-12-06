"""Local BGE embeddings for both documents and queries."""

from typing import Protocol

MODEL_ID = "BAAI/bge-small-en-v1.5"
MODEL_REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
DIMENSIONS = 384
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


class Embedder(Protocol):
    model_id: str
    dimensions: int

    def embed_documents(self, texts: list[str]) -> list[list[float]]: ...

    def embed_query(self, text: str) -> list[float]: ...


class BGEEmbedder:
    model_id = f"{MODEL_ID}@{MODEL_REVISION}"
    dimensions = DIMENSIONS

    def __init__(self) -> None:
        from sentence_transformers import SentenceTransformer

        self._model = SentenceTransformer(
            MODEL_ID, revision=MODEL_REVISION, device="cpu"
        )
        if self._model.get_sentence_embedding_dimension() != self.dimensions:
            raise ValueError("Unexpected embedding model dimensions")

    def _encode(
        self,
        texts: list[str],
        *,
        truncate_oversized: bool = False,
    ) -> list[list[float]]:
        for text in texts:
            if truncate_oversized:
                tokens = self._model.tokenizer(
                    text,
                    truncation=True,
                    max_length=self._model.max_seq_length,
                    add_special_tokens=True,
                )["input_ids"]
            else:
                tokens = self._model.tokenizer(
                    text,
                    truncation=False,
                    add_special_tokens=True,
                )["input_ids"]
            if len(tokens) > self._model.max_seq_length:
                raise ValueError("Text exceeds the embedding model's token limit")
        return self._model.encode(
            texts, normalize_embeddings=True, show_progress_bar=False
        ).tolist()

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._encode(texts)

    def embed_query(self, text: str) -> list[float]:
        return self._encode(
            [QUERY_PREFIX + text],
            truncate_oversized=True,
        )[0]
