"""Normalisation of UI/API filter inputs into OpenSearch term filters.

Supports filtering documents by topic, company (ticker), year and document role
(``target`` / ``distractor``). The special UI value ``"Все"`` (all) is dropped.
"""

from typing import Any, Dict, Optional


def normalize_filters(
    topic: Optional[str] = None,
    company: Optional[str] = None,
    year: Optional[str] = None,
    role: Optional[str] = None,
) -> Dict[str, Any]:
    filters: Dict[str, Any] = {}

    if topic and topic != "Все":
        filters["topics"] = topic

    if company:
        filters["company"] = company.upper()

    if year:
        filters["year"] = str(year)

    if role and role != "Все":
        filters["role"] = role

    return filters
