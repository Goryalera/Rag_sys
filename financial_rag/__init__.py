"""Financial RAG — hybrid retrieval over FinQA financial-report fragments.

Pipeline: document prep → semantic chunking → OpenSearch indexing (dense + BM25)
→ hybrid retrieval (HyDE + RRF fusion + BGE reranking) → GigaChat 2 Max answers.
"""

__version__ = "1.0.0"
