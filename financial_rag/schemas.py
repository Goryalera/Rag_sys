"""Dataclasses shared across the pipeline (documents, chunks, answers)."""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass
class Document:
    """A raw document loaded from disk before chunking."""

    text: str
    metadata: Dict[str, Any]


@dataclass
class Chunk:
    """A semantic chunk ready to be embedded and indexed."""

    id: str
    text: str
    metadata: Dict[str, Any]


@dataclass
class RetrievedChunk:
    """A chunk returned by retrieval, carrying retrieval/rerank scores."""

    id: str
    text: str
    metadata: Dict[str, Any]
    retrieval_score: Optional[float] = None
    rerank_score: Optional[float] = None


@dataclass
class RAGAnswer:
    """The final answer plus the sources it was grounded on."""

    question: str
    answer: str
    sources: List[RetrievedChunk] = field(default_factory=list)
