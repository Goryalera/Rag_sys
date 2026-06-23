"""Small, dependency-free helpers used across the project."""

import json
from pathlib import Path
from typing import Any, Dict


def save_json(data: Dict[str, Any], path: str) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        json.dump(data, file, ensure_ascii=False, indent=2)


def load_json(path: str) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def truncate_text(text: str, max_chars: int = 1000) -> str:
    if len(text) <= max_chars:
        return text
    return text[:max_chars] + "..."


def format_source(metadata: Dict[str, Any]) -> str:
    """Human-readable label for a source chunk, used by the UI and prompts."""
    source = metadata.get("source", "unknown")
    company = metadata.get("company")
    year = metadata.get("year")
    page = metadata.get("page")

    prefix = " / ".join(str(value) for value in [company, year] if value)

    if page:
        if prefix:
            return f"{prefix} | {source}, стр. {page}"
        return f"{source}, стр. {page}"

    if prefix:
        return f"{prefix} | {source}"
    return source
