"""
Embedding generation module using Sentence Transformers.

Uses the exact same model (default: sentence-transformers/all-MiniLM-L6-v2)
to convert both document chunks and user questions into dense vector embeddings.
"""

from typing import List
from sentence_transformers import SentenceTransformer

from backend.config import EMBEDDING_MODEL


class EmbeddingService:
    """Wrapper around SentenceTransformer that loads the model once and reuses it."""

    def __init__(self, model_name: str = EMBEDDING_MODEL) -> None:
        self.model_name = model_name
        self._model: SentenceTransformer | None = None

    def _get_model(self) -> SentenceTransformer:
        if self._model is None:
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """
        Generate normalized vector embeddings for a list of document chunks.

        Args:
            texts: List of chunk strings.

        Returns:
            List of float vectors (each of length 384 for all-MiniLM-L6-v2).
        """
        if not texts:
            return []
        model = self._get_model()
        vectors = model.encode(
            texts,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vectors.tolist()

    def embed_query(self, query: str) -> List[float]:
        """
        Generate a normalized vector embedding for a single user question.

        Uses the exact same model as embed_texts so query and chunk vectors
        live in the same vector space.
        """
        cleaned = query.strip()
        if not cleaned:
            raise ValueError("Query text cannot be empty.")
        model = self._get_model()
        vector = model.encode(
            cleaned,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        return vector.tolist()


# Shared singleton instance used across ingestion and retrieval
embedding_service = EmbeddingService()
