"""Cross-encoder reranking with a BGE reranker.

The hybrid retriever returns a broad candidate set; the BGE reranker scores each
(query, chunk) pair jointly and keeps the most relevant ``top_k``.
"""

from typing import List

from FlagEmbedding import FlagReranker

from financial_rag.config import RERANKER_MODEL
from financial_rag.schemas import RetrievedChunk


class BGEReranker:
    def __init__(self, model_name: str = RERANKER_MODEL):
        self.reranker = FlagReranker(model_name, use_fp16=True)

    def rerank(
        self, query: str, documents: List[RetrievedChunk], top_k: int
    ) -> List[RetrievedChunk]:
        if not documents:
            return []

        pairs = [[query, document.text] for document in documents]
        scores = self.reranker.compute_score(pairs)
        if isinstance(scores, float):
            scores = [scores]

        for document, score in zip(documents, scores):
            document.rerank_score = float(score)

        documents.sort(key=lambda document: document.rerank_score or 0.0, reverse=True)
        return documents[:top_k]
