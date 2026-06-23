"""Ingestion pipeline: load -> semantic chunk -> embed -> index in OpenSearch.

BM25 is handled natively by OpenSearch's analysed ``text`` field, so the only
vectors we precompute here are the dense embeddings.
"""

from typing import Optional

from financial_rag.config import RAW_DOCS_DIR
from financial_rag.indexing.opensearch_store import OpenSearchStore
from financial_rag.ingestion.chunking import SemanticChunker
from financial_rag.ingestion.embeddings import DenseEmbedder
from financial_rag.ingestion.loaders import load_documents_from_folder


class IngestionPipeline:
    def __init__(
        self,
        embedder: Optional[DenseEmbedder] = None,
        chunker: Optional[SemanticChunker] = None,
        store: Optional[OpenSearchStore] = None,
    ):
        self.embedder = embedder or DenseEmbedder()
        self.chunker = chunker or SemanticChunker(embedder=self.embedder)
        self.store = store or OpenSearchStore()

    def run(self, raw_docs_dir: str = RAW_DOCS_DIR, recreate: bool = True) -> int:
        print("Loading documents...")
        documents = load_documents_from_folder(raw_docs_dir)
        print(f"Loaded documents: {len(documents)}")

        print("Semantic chunking...")
        chunks = self.chunker.chunk_documents(documents)
        print(f"Created chunks: {len(chunks)}")

        print("Creating dense embeddings...")
        dense_vectors = self.embedder.embed_texts([chunk.text for chunk in chunks])

        if recreate:
            print("Recreating OpenSearch index...")
            self.store.recreate_index()

        print("Indexing chunks in OpenSearch...")
        self.store.index_chunks(chunks=chunks, dense_vectors=dense_vectors)

        print("Ingestion completed.")
        return len(chunks)


def main() -> None:
    IngestionPipeline().run()


if __name__ == "__main__":
    main()
