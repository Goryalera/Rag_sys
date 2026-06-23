"""End-to-end retrieval pipeline.

Steps:
1. (optional) HyDE — expand the question into a hypothetical answer fragment.
2. Dense embedding of ``question + hyde`` for kNN search.
3. Hybrid search in OpenSearch — dense kNN + BM25, fused with RRF.
4. BGE reranking of the candidate set down to ``FINAL_TOP_K``.

Metadata filters (company / year / topic / role) are applied at the OpenSearch
query level so they constrain both the dense and BM25 legs.
"""

from typing import Any, Dict, List, Optional

from financial_rag.config import (
    FINAL_TOP_K,
    INITIAL_RETRIEVAL_LIMIT,
    USE_HYDE,
)
from financial_rag.indexing.opensearch_store import OpenSearchStore
from financial_rag.ingestion.embeddings import DenseEmbedder
from financial_rag.retrieval.hyde import HyDEGenerator
from financial_rag.retrieval.reranker import BGEReranker
from financial_rag.schemas import RetrievedChunk


class RetrieverPipeline:
    def __init__(
        self,
        embedder: Optional[DenseEmbedder] = None,
        store: Optional[OpenSearchStore] = None,
        reranker: Optional[BGEReranker] = None,
        hyde: Optional[HyDEGenerator] = None,
        use_hyde: bool = USE_HYDE,
    ):
        self.embedder = embedder or DenseEmbedder()
        self.store = store or OpenSearchStore()
        self.reranker = reranker or BGEReranker()
        self.use_hyde = use_hyde
        self.hyde = hyde if hyde is not None else (HyDEGenerator() if use_hyde else None)

    def retrieve(
        self,
        question: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        top_k: int = FINAL_TOP_K,
        initial_limit: int = INITIAL_RETRIEVAL_LIMIT,
    ) -> List[RetrievedChunk]:
        dense_query = question
        if self.use_hyde and self.hyde is not None:
            hyde_text = self.hyde.generate(question)
            dense_query = f"{question}\n\n{hyde_text}"

        dense_vector = self.embedder.embed_text(dense_query)

        candidates = self.store.hybrid_search(
            dense_vector=dense_vector,
            query_text=question,
            metadata_filters=metadata_filters,
            limit=initial_limit,
        )

        return self.reranker.rerank(query=question, documents=candidates, top_k=top_k)
