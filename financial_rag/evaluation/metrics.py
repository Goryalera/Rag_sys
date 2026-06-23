"""Retrieval metric helpers: rank lookup, Hit@K, MRR, no-answer accuracy."""

from typing import List, Optional

from financial_rag.schemas import RetrievedChunk


def source_rank(sources: List[RetrievedChunk], source_id: str) -> Optional[int]:
    """1-based rank of the gold source among retrieved chunks, or ``None``."""
    for index, source in enumerate(sources, start=1):
        if source.metadata.get("finqa_id") == source_id:
            return index
    return None


def hit_at_k(rank: Optional[int], k: int) -> bool:
    return rank is not None and rank <= k


def reciprocal_rank(rank: Optional[int]) -> float:
    return 1.0 / rank if rank else 0.0
