"""CLI entry point: run the RAGAS + retrieval-metrics evaluation.

Usage:  python -m scripts.evaluate   (or)   python scripts/evaluate.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from financial_rag.evaluation.evaluator import main  # noqa: E402

if __name__ == "__main__":
    main()
