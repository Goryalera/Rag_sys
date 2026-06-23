"""OpenSearch-backed hybrid index.

A single index stores, for every chunk:

* ``text``          - analysed field used for **BM25 sparse retrieval**;
* ``dense_vector``  - ``knn_vector`` field used for **dense retrieval** (HNSW,
  cosine similarity);
* metadata keyword fields (``company``, ``year``, ``role``, ``topics`` …) used
  for filtering.

``hybrid_search`` runs the dense kNN query and the BM25 query independently and
fuses their rankings with Reciprocal Rank Fusion (RRF), which needs no score
normalisation and is robust to the different score scales of the two retrievers.
"""

from typing import Any, Dict, List, Optional

from opensearchpy import OpenSearch
from opensearchpy.helpers import bulk

from financial_rag.config import (
    DENSE_VECTOR_SIZE,
    OPENSEARCH_HOST,
    OPENSEARCH_INDEX_NAME,
    OPENSEARCH_PASSWORD,
    OPENSEARCH_PORT,
    OPENSEARCH_USE_SSL,
    OPENSEARCH_USER,
    OPENSEARCH_VERIFY_CERTS,
    RRF_K,
)
from financial_rag.schemas import Chunk, RetrievedChunk

# Metadata fields kept as exact-match keywords for filtering.
KEYWORD_FIELDS = ["source", "company", "year", "role", "topics", "finqa_id", "file_type"]


class OpenSearchStore:
    def __init__(self, index_name: str = OPENSEARCH_INDEX_NAME):
        self.index_name = index_name
        self.client = OpenSearch(
            hosts=[{"host": OPENSEARCH_HOST, "port": OPENSEARCH_PORT}],
            http_auth=(OPENSEARCH_USER, OPENSEARCH_PASSWORD),
            use_ssl=OPENSEARCH_USE_SSL,
            verify_certs=OPENSEARCH_VERIFY_CERTS,
            ssl_show_warn=False,
        )

    # ------------------------------------------------------------------ #
    # Index lifecycle
    # ------------------------------------------------------------------ #
    def _index_body(self) -> Dict[str, Any]:
        properties: Dict[str, Any] = {
            "text": {"type": "text"},
            "dense_vector": {
                "type": "knn_vector",
                "dimension": DENSE_VECTOR_SIZE,
                "method": {
                    "name": "hnsw",
                    "space_type": "cosinesimil",
                    "engine": "lucene",
                },
            },
            "page": {"type": "integer"},
        }
        for field_name in KEYWORD_FIELDS:
            properties[field_name] = {"type": "keyword"}

        return {
            "settings": {"index": {"knn": True}},
            "mappings": {"properties": properties},
        }

    def recreate_index(self) -> None:
        if self.client.indices.exists(index=self.index_name):
            self.client.indices.delete(index=self.index_name)
        self.client.indices.create(index=self.index_name, body=self._index_body())

    # ------------------------------------------------------------------ #
    # Writing
    # ------------------------------------------------------------------ #
    def index_chunks(self, chunks: List[Chunk], dense_vectors: List[List[float]]) -> None:
        actions = []
        for chunk, vector in zip(chunks, dense_vectors):
            source: Dict[str, Any] = {"text": chunk.text, "dense_vector": vector}
            source.update(chunk.metadata)
            actions.append(
                {"_index": self.index_name, "_id": chunk.id, "_source": source}
            )
        bulk(self.client, actions)
        self.client.indices.refresh(index=self.index_name)

    # ------------------------------------------------------------------ #
    # Filtering
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_filters(metadata_filters: Optional[Dict[str, Any]]) -> List[Dict[str, Any]]:
        if not metadata_filters:
            return []
        return [
            {"term": {key: value}} for key, value in metadata_filters.items()
        ]

    def _to_retrieved(self, hit: Dict[str, Any]) -> RetrievedChunk:
        source = dict(hit.get("_source", {}))
        text = source.pop("text", "")
        source.pop("dense_vector", None)
        return RetrievedChunk(
            id=str(hit.get("_id")),
            text=text,
            metadata=source,
            retrieval_score=hit.get("_score"),
        )

    # ------------------------------------------------------------------ #
    # Retrieval primitives
    # ------------------------------------------------------------------ #
    def dense_search(
        self,
        dense_vector: List[float],
        metadata_filters: Optional[Dict[str, Any]] = None,
        limit: int = 50,
    ) -> List[RetrievedChunk]:
        knn_query: Dict[str, Any] = {
            "dense_vector": {"vector": dense_vector, "k": limit}
        }
        filters = self._build_filters(metadata_filters)
        if filters:
            knn_query["dense_vector"]["filter"] = {"bool": {"filter": filters}}

        body = {"size": limit, "query": {"knn": knn_query}}
        response = self.client.search(index=self.index_name, body=body)
        return [self._to_retrieved(hit) for hit in response["hits"]["hits"]]

    def bm25_search(
        self,
        query_text: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        limit: int = 50,
    ) -> List[RetrievedChunk]:
        body = {
            "size": limit,
            "query": {
                "bool": {
                    "must": [{"match": {"text": query_text}}],
                    "filter": self._build_filters(metadata_filters),
                }
            },
        }
        response = self.client.search(index=self.index_name, body=body)
        return [self._to_retrieved(hit) for hit in response["hits"]["hits"]]

    # ------------------------------------------------------------------ #
    # Hybrid retrieval (dense + BM25 fused with RRF)
    # ------------------------------------------------------------------ #
    def hybrid_search(
        self,
        dense_vector: List[float],
        query_text: str,
        metadata_filters: Optional[Dict[str, Any]] = None,
        limit: int = 50,
        rrf_k: int = RRF_K,
    ) -> List[RetrievedChunk]:
        dense_hits = self.dense_search(dense_vector, metadata_filters, limit)
        bm25_hits = self.bm25_search(query_text, metadata_filters, limit)

        fused: Dict[str, RetrievedChunk] = {}
        scores: Dict[str, float] = {}

        for ranked in (dense_hits, bm25_hits):
            for rank, chunk in enumerate(ranked, start=1):
                scores[chunk.id] = scores.get(chunk.id, 0.0) + 1.0 / (rrf_k + rank)
                fused.setdefault(chunk.id, chunk)

        for chunk_id, chunk in fused.items():
            chunk.retrieval_score = scores[chunk_id]

        ranked_chunks = sorted(
            fused.values(), key=lambda c: c.retrieval_score or 0.0, reverse=True
        )
        return ranked_chunks[:limit]
