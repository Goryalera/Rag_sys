"""Centralised configuration for the Financial RAG system.

All tunable values are read from environment variables (see ``.env.example``)
with sensible defaults so the project runs out of the box against a local
OpenSearch instance.
"""

import os

from dotenv import load_dotenv

load_dotenv()


# --------------------------------------------------------------------------- #
# OpenSearch (vector store + BM25)
# --------------------------------------------------------------------------- #
OPENSEARCH_HOST = os.getenv("OPENSEARCH_HOST", "localhost")
OPENSEARCH_PORT = int(os.getenv("OPENSEARCH_PORT", "9200"))
OPENSEARCH_USER = os.getenv("OPENSEARCH_USER", "admin")
OPENSEARCH_PASSWORD = os.getenv("OPENSEARCH_PASSWORD", "admin")
OPENSEARCH_USE_SSL = os.getenv("OPENSEARCH_USE_SSL", "false").lower() == "true"
OPENSEARCH_VERIFY_CERTS = os.getenv("OPENSEARCH_VERIFY_CERTS", "false").lower() == "true"
OPENSEARCH_INDEX_NAME = os.getenv("OPENSEARCH_INDEX_NAME", "financial_reports")


# --------------------------------------------------------------------------- #
# LLM provider selection (generation + HyDE)
# --------------------------------------------------------------------------- #
# Which backend to use for answer generation and HyDE: "gigachat" or "openrouter".
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "gigachat").lower()


# --------------------------------------------------------------------------- #
# GigaChat (generation + HyDE)
# --------------------------------------------------------------------------- #
# Authorization key ("client_id:client_secret" in base64) issued in the
# GigaChat developer cabinet.
GIGACHAT_CREDENTIALS = os.getenv("GIGACHAT_CREDENTIALS", "")
GIGACHAT_SCOPE = os.getenv("GIGACHAT_SCOPE", "GIGACHAT_API_PERS")
GIGACHAT_MODEL = os.getenv("GIGACHAT_MODEL", "GigaChat-2-Max")
GIGACHAT_VERIFY_SSL_CERTS = (
    os.getenv("GIGACHAT_VERIFY_SSL_CERTS", "false").lower() == "true"
)


# --------------------------------------------------------------------------- #
# OpenRouter (OpenAI-compatible gateway, e.g. DeepSeek V4 Flash)
# --------------------------------------------------------------------------- #
# API key from https://openrouter.ai/keys
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
OPENROUTER_BASE_URL = os.getenv(
    "OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1"
)
# Model slug from the OpenRouter catalog (https://openrouter.ai/models).
OPENROUTER_MODEL = os.getenv("OPENROUTER_MODEL", "deepseek/deepseek-v4-flash")


# --------------------------------------------------------------------------- #
# Embeddings (dense retrieval)
# --------------------------------------------------------------------------- #
DENSE_EMBEDDING_MODEL = os.getenv("DENSE_EMBEDDING_MODEL", "BAAI/bge-m3")
DENSE_VECTOR_SIZE = int(os.getenv("DENSE_VECTOR_SIZE", "1024"))


# --------------------------------------------------------------------------- #
# Reranker
# --------------------------------------------------------------------------- #
RERANKER_MODEL = os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-large")


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #
SEMANTIC_SIMILARITY_THRESHOLD = float(os.getenv("SEMANTIC_SIMILARITY_THRESHOLD", "0.65"))
MAX_CHUNK_CHARS = int(os.getenv("MAX_CHUNK_CHARS", "3000"))


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #
INITIAL_RETRIEVAL_LIMIT = int(os.getenv("INITIAL_RETRIEVAL_LIMIT", "50"))
FINAL_TOP_K = int(os.getenv("FINAL_TOP_K", "5"))
RRF_K = int(os.getenv("RRF_K", "60"))
USE_HYDE = os.getenv("USE_HYDE", "true").lower() == "true"


# --------------------------------------------------------------------------- #
# Generation
# --------------------------------------------------------------------------- #
TEMPERATURE = float(os.getenv("TEMPERATURE", "0"))
MAX_OUTPUT_TOKENS = int(os.getenv("MAX_OUTPUT_TOKENS", "800"))
NO_ANSWER_PHRASE = "нет достаточно информации"


# --------------------------------------------------------------------------- #
# Paths
# --------------------------------------------------------------------------- #
RAW_DOCS_DIR = os.getenv("RAW_DOCS_DIR", "data/raw_docs")
PROCESSED_DOCS_DIR = os.getenv("PROCESSED_DOCS_DIR", "data/processed")
EVAL_DATASET_PATH = os.getenv("EVAL_DATASET_PATH", "data/eval_dataset.csv")
RAGAS_RESULTS_PATH = os.getenv("RAGAS_RESULTS_PATH", "data/processed/ragas_results.json")
