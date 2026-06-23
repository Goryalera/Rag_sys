"""CLI entry point: build the OpenSearch index from prepared documents.

Usage:  python -m scripts.ingest   (or)   python scripts/ingest.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from financial_rag.ingestion.pipeline import main  # noqa: E402

if __name__ == "__main__":
    main()
