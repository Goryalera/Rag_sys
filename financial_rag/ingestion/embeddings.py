"""Dense embeddings via a Sentence-Transformers model (BGE-M3 by default).

The model is loaded lazily and cached, so the same instance is reused by both
chunking (semantic splitting) and ingestion/retrieval (vectorisation).
"""

from functools import lru_cache
from typing import List

from sentence_transformers import SentenceTransformer

from financial_rag.config import DENSE_EMBEDDING_MODEL


@lru_cache(maxsize=2)
def _load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


class DenseEmbedder:
    """Thin wrapper around a Sentence-Transformers model producing unit vectors."""

    def __init__(self, model_name: str = DENSE_EMBEDDING_MODEL):
        self.model_name = model_name
        self.model = _load_model(model_name)

    def embed_text(self, text: str) -> List[float]:
        vector = self.model.encode(text, normalize_embeddings=True)
        return vector.tolist()

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        vectors = self.model.encode(
            texts,
            normalize_embeddings=True,
            batch_size=16,
            show_progress_bar=True,
        )
        return vectors.tolist()
