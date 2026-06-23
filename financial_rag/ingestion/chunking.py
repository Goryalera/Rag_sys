"""Semantic chunking.

Documents are split into paragraphs which are then greedily merged into chunks
while consecutive paragraphs stay semantically similar (cosine similarity of
their embeddings above a threshold). A chunk is also closed when it grows past
``max_chunk_chars``. This keeps topically-coherent text together instead of
cutting on fixed token windows.
"""

import uuid
from typing import List, Optional

from sklearn.metrics.pairwise import cosine_similarity

from financial_rag.config import MAX_CHUNK_CHARS, SEMANTIC_SIMILARITY_THRESHOLD
from financial_rag.ingestion.embeddings import DenseEmbedder
from financial_rag.schemas import Chunk, Document


class SemanticChunker:
    def __init__(
        self,
        embedder: Optional[DenseEmbedder] = None,
        threshold: float = SEMANTIC_SIMILARITY_THRESHOLD,
        max_chunk_chars: int = MAX_CHUNK_CHARS,
    ):
        self.embedder = embedder or DenseEmbedder()
        self.threshold = threshold
        self.max_chunk_chars = max_chunk_chars

    @staticmethod
    def _split_into_paragraphs(text: str) -> List[str]:
        paragraphs = [p.strip() for p in text.split("\n\n")]
        return [p for p in paragraphs if len(p) > 20]

    def _new_chunk(self, text: str, metadata: dict) -> Chunk:
        return Chunk(id=str(uuid.uuid4()), text=text, metadata=dict(metadata))

    def chunk_document(self, document: Document) -> List[Chunk]:
        paragraphs = self._split_into_paragraphs(document.text)
        if not paragraphs:
            return []

        if len(paragraphs) == 1:
            return [self._new_chunk(paragraphs[0], document.metadata)]

        embeddings = self.embedder.model.encode(paragraphs, normalize_embeddings=True)

        chunks: List[Chunk] = []
        current_chunk = [paragraphs[0]]

        for i in range(1, len(paragraphs)):
            similarity = cosine_similarity([embeddings[i - 1]], [embeddings[i]])[0][0]
            current_text = "\n\n".join(current_chunk)

            if similarity < self.threshold or len(current_text) > self.max_chunk_chars:
                chunks.append(self._new_chunk(current_text, document.metadata))
                current_chunk = [paragraphs[i]]
            else:
                current_chunk.append(paragraphs[i])

        if current_chunk:
            chunks.append(self._new_chunk("\n\n".join(current_chunk), document.metadata))

        return chunks

    def chunk_documents(self, documents: List[Document]) -> List[Chunk]:
        all_chunks: List[Chunk] = []
        for document in documents:
            all_chunks.extend(self.chunk_document(document))
        return all_chunks
