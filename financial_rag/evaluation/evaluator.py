"""Quality evaluation pipeline.

Runs the full RAG pipeline over an eval CSV and reports:

* **Retrieval** — Hit@5, MRR, no-answer accuracy (from gold ``source_id`` /
  ``answerable`` columns).
* **Generation** — RAGAS ``faithfulness`` and ``answer_relevancy``.

Results (per-row detail + aggregate metrics) are written to
``RAGAS_RESULTS_PATH``.
"""

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd
from datasets import Dataset
from ragas import evaluate as ragas_evaluate
from ragas.metrics import answer_relevancy, faithfulness

from financial_rag.config import (
    EVAL_DATASET_PATH,
    FINAL_TOP_K,
    NO_ANSWER_PHRASE,
    RAGAS_RESULTS_PATH,
)
from financial_rag.evaluation.metrics import hit_at_k, reciprocal_rank, source_rank
from financial_rag.generation.generator import AnswerGenerator
from financial_rag.retrieval.pipeline import RetrieverPipeline


def serialize_ragas_result(result: Any) -> Any:
    if hasattr(result, "to_pandas"):
        return result.to_pandas().to_dict(orient="records")
    if hasattr(result, "scores"):
        return result.scores
    try:
        return dict(result)
    except TypeError:
        return str(result)


class Evaluator:
    def __init__(
        self,
        retriever: RetrieverPipeline = None,
        generator: AnswerGenerator = None,
        top_k: int = FINAL_TOP_K,
    ):
        self.retriever = retriever or RetrieverPipeline()
        self.generator = generator or AnswerGenerator()
        self.top_k = top_k

    def run(
        self,
        eval_path: str = EVAL_DATASET_PATH,
        output_path: str = RAGAS_RESULTS_PATH,
    ) -> Dict[str, Any]:
        df = pd.read_csv(eval_path)

        ragas_rows: List[Dict[str, Any]] = []
        detailed_rows: List[Dict[str, Any]] = []
        hit_count = 0
        reciprocal_ranks: List[float] = []
        no_answer_total = 0
        no_answer_correct = 0

        for _, row in df.iterrows():
            question = row["question"]
            ground_truth = row["ground_truth"]
            source_id = row.get("source_id", "")
            answerable = str(row.get("answerable", "true")).lower() == "true"

            sources = self.retriever.retrieve(question)
            result = self.generator.generate(question, sources)

            rank = source_rank(sources, source_id) if answerable else None
            if answerable:
                if hit_at_k(rank, self.top_k):
                    hit_count += 1
                reciprocal_ranks.append(reciprocal_rank(rank))
            else:
                no_answer_total += 1
                if NO_ANSWER_PHRASE in result.answer.lower():
                    no_answer_correct += 1

            ragas_rows.append(
                {
                    "question": question,
                    "answer": result.answer,
                    "contexts": [source.text for source in sources],
                    "ground_truth": ground_truth,
                    "reference": ground_truth,
                }
            )
            detailed_rows.append(
                {
                    "question": question,
                    "answer": result.answer,
                    "ground_truth": ground_truth,
                    "answerable": answerable,
                    "source_id": source_id,
                    "source_rank": rank,
                    "retrieved_ids": [
                        source.metadata.get("finqa_id") for source in sources
                    ],
                }
            )

        dataset = Dataset.from_list(ragas_rows)
        ragas_result = ragas_evaluate(
            dataset, metrics=[faithfulness, answer_relevancy]
        )

        answerable_total = sum(1 for row in detailed_rows if row["answerable"])
        metrics = {
            f"retrieval_hit_at_{self.top_k}": hit_count / max(answerable_total, 1),
            "retrieval_mrr": sum(reciprocal_ranks) / max(len(reciprocal_ranks), 1),
            "no_answer_accuracy": no_answer_correct / max(no_answer_total, 1),
            "answerable_questions": answerable_total,
            "no_answer_questions": no_answer_total,
            "ragas": serialize_ragas_result(ragas_result),
        }

        output = {"metrics": metrics, "rows": detailed_rows}
        Path(output_path).parent.mkdir(parents=True, exist_ok=True)
        Path(output_path).write_text(
            json.dumps(output, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return metrics


def main() -> None:
    metrics = Evaluator().run()
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
