import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple


TOPICS = {
    "revenue_sales": [
        "revenue",
        "revenues",
        "sales",
        "net sales",
        "total revenue",
        "product sales",
        "service revenue",
    ],
    "profitability": [
        "profit",
        "gross profit",
        "operating income",
        "operating margin",
        "net income",
        "earnings",
        "income from operations",
        "ebitda",
        "margin",
    ],
    "expenses_costs": [
        "expense",
        "expenses",
        "cost",
        "costs",
        "cost of",
        "research and development",
        "selling general and administrative",
        "sg&a",
        "operating expenses",
    ],
    "cash_flow_liquidity": [
        "cash flow",
        "cash flows",
        "operating activities",
        "investing activities",
        "financing activities",
        "liquidity",
        "working capital",
        "cash and cash equivalents",
        "free cash flow",
    ],
    "debt_liabilities": [
        "debt",
        "liabilities",
        "liability",
        "borrowings",
        "notes payable",
        "long-term debt",
        "short-term debt",
        "obligations",
        "credit facility",
    ],
    "segments_geography": [
        "segment",
        "segments",
        "geographic",
        "geographical",
        "region",
        "regions",
        "north america",
        "europe",
        "asia",
        "international",
        "domestic",
        "foreign",
    ],
}

DISTRACTOR_TERMS = [
    "assets",
    "shareholders",
    "equity",
    "tax",
    "taxes",
    "compensation",
    "lease",
    "leases",
    "pension",
    "benefit",
    "derivative",
    "fair value",
    "securities",
    "shares",
    "stock",
    "repurchase",
    "acquisition",
    "depreciation",
    "amortization",
]

QUESTION_TYPE_TERMS = {
    "segment_geography": ["segment", "geographic", "region", "country", "international"],
    "simple_percentage_change": ["percentage", "percent", "%", "growth", "rate"],
    "year_comparison": ["increase", "decrease", "higher", "lower", "change", "compared"],
    "single_value": ["what", "how much", "how many", "amount", "balance"],
}


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


def contains_any(text: str, terms: Iterable[str]) -> bool:
    return any(term in text for term in terms)


def load_json(path: Path) -> List[Dict[str, Any]]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def item_text(item: Dict[str, Any]) -> str:
    pre = " ".join(item.get("pre_text") or [])
    post = " ".join(item.get("post_text") or [])
    table = " ".join(" ".join(str(cell) for cell in row) for row in item.get("table") or [])
    question = item.get("qa", {}).get("question", "")
    return normalize(f"{pre} {table} {post} {question}")


def useful_context_lines(item: Dict[str, Any], limit_each_side: int = 4) -> Tuple[List[str], List[str]]:
    def clean(lines: List[str]) -> List[str]:
        cleaned = []
        for line in lines:
            line = re.sub(r"\s+", " ", str(line)).strip()
            if len(line) > 30 and line != ".":
                cleaned.append(line)
        return cleaned

    pre = clean(item.get("pre_text") or [])
    post = clean(item.get("post_text") or [])
    return pre[-limit_each_side:], post[:limit_each_side]


def has_table_and_text(item: Dict[str, Any]) -> bool:
    table = item.get("table") or []
    pre, post = useful_context_lines(item)
    return len(table) >= 2 and sum(len(line) for line in pre + post) >= 160


def classify_topics(text: str) -> List[str]:
    return [topic for topic, terms in TOPICS.items() if contains_any(text, terms)]


def classify_question(question: str) -> str:
    q = normalize(question)
    for question_type, terms in QUESTION_TYPE_TERMS.items():
        if contains_any(q, terms):
            return question_type
    return "single_value"


def score_item(item: Dict[str, Any]) -> int:
    text = item_text(item)
    table_text = normalize(" ".join(" ".join(str(cell) for cell in row) for row in item.get("table") or []))
    question = normalize(item.get("qa", {}).get("question", ""))
    topics = classify_topics(text)

    score = len(topics) * 4
    score += sum(3 for terms in TOPICS.values() for term in terms if term in table_text)
    score += sum(2 for terms in TOPICS.values() for term in terms if term in question)
    score += min(len(item.get("table") or []), 10)
    if len(topics) >= 2:
        score += 4
    return score


def fragment_key(item: Dict[str, Any]) -> str:
    return item.get("filename") or item.get("id", "")


def dedupe_best_by_fragment(items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    best: Dict[str, Dict[str, Any]] = {}
    for item in items:
        key = fragment_key(item)
        item["_score"] = score_item(item)
        if key not in best or item["_score"] > best[key].get("_score", 0):
            best[key] = item
    return list(best.values())


def table_to_markdown(table: List[List[Any]]) -> str:
    if not table:
        return ""

    rows = [[str(cell).strip() for cell in row] for row in table]
    width = max(len(row) for row in rows)
    rows = [row + [""] * (width - len(row)) for row in rows]
    header = rows[0]
    separator = ["---"] * width
    body = rows[1:]

    def fmt(row: List[str]) -> str:
        return "| " + " | ".join(row) + " |"

    return "\n".join([fmt(header), fmt(separator), *[fmt(row) for row in body]])


def document_text(item: Dict[str, Any], topics: List[str], role: str) -> str:
    pre, post = useful_context_lines(item)
    table = table_to_markdown(item.get("table_ori") or item.get("table") or [])
    qa = item.get("qa", {})
    source = item.get("filename", "unknown")

    parts = [
        f"Source: {source}",
        f"FinQA ID: {item.get('id', '')}",
        f"Document role: {role}",
        f"Topics: {', '.join(topics) if topics else 'distractor'}",
        "",
        "Context before table:",
        "\n".join(pre) if pre else "No relevant preceding text.",
        "",
        "Financial table:",
        table,
        "",
        "Context after table:",
        "\n".join(post) if post else "No relevant following text.",
    ]

    return "\n".join(parts).strip() + "\n"


def safe_name(value: str) -> str:
    value = re.sub(r"[^a-zA-Z0-9_.-]+", "_", value)
    return value.strip("_")[:120]


def select_balanced(items: List[Dict[str, Any]], target_count: int) -> List[Dict[str, Any]]:
    by_topic = {topic: [] for topic in TOPICS}
    for item in items:
        text = item_text(item)
        topics = classify_topics(text)
        item["_topics"] = topics
        item["_score"] = score_item(item)
        for topic in topics:
            by_topic[topic].append(item)

    for topic_items in by_topic.values():
        topic_items.sort(key=lambda x: (-x["_score"], x.get("id", "")))

    selected: Dict[str, Dict[str, Any]] = {}
    per_topic = max(1, target_count // len(TOPICS))
    for topic in TOPICS:
        for item in by_topic[topic][:per_topic]:
            selected[item["id"]] = item

    remaining = sorted(items, key=lambda x: (-x["_score"], x.get("id", "")))
    for item in remaining:
        if len(selected) >= target_count:
            break
        selected[item["id"]] = item

    return list(selected.values())[:target_count]


def write_documents(items: List[Dict[str, Any]], out_dir: Path, role: str) -> List[Dict[str, Any]]:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest = []
    for index, item in enumerate(items, start=1):
        topics = item.get("_topics") or classify_topics(item_text(item))
        path = out_dir / f"{index:04d}_{role}_{safe_name(item.get('id', 'doc'))}.txt"
        path.write_text(document_text(item, topics, role), encoding="utf-8")
        manifest.append(
            {
                "path": str(path.as_posix()),
                "id": item.get("id", ""),
                "filename": item.get("filename", ""),
                "role": role,
                "topics": topics,
                "score": item.get("_score", score_item(item)),
                "question": item.get("qa", {}).get("question", ""),
                "answer": item.get("qa", {}).get("answer", ""),
            }
        )
    return manifest


def build_eval_rows(items: List[Dict[str, Any]], total: int, no_answer_count: int) -> List[Dict[str, str]]:
    answerable_count = total - no_answer_count
    candidates = [
        item
        for item in sorted(items, key=lambda x: (-x.get("_score", 0), x.get("id", "")))
        if item.get("qa", {}).get("question") and str(item.get("qa", {}).get("answer", "")).strip()
    ]

    rows = []
    type_targets = {
        "single_value": 25,
        "year_comparison": 20,
        "simple_percentage_change": 30,
        "segment_geography": 20,
    }
    selected_ids = set()

    for question_type, quota in type_targets.items():
        for item in candidates:
            if len([row for row in rows if row["question_type"] == question_type]) >= quota:
                break
            if item.get("id") in selected_ids:
                continue
            if classify_question(item["qa"]["question"]) == question_type:
                selected_ids.add(item["id"])
                qa = item["qa"]
                rows.append(
                    {
                        "question": qa["question"],
                        "ground_truth": str(qa.get("answer", "")),
                        "answerable": "true",
                        "source_id": item.get("id", ""),
                        "question_type": question_type,
                        "topics": ";".join(item.get("_topics") or classify_topics(item_text(item))),
                    }
                )

    for item in candidates:
        if len(rows) >= answerable_count:
            break
        if item.get("id") in selected_ids:
            continue
        qa = item["qa"]
        rows.append(
            {
                "question": qa["question"],
                "ground_truth": str(qa.get("answer", "")),
                "answerable": "true",
                "source_id": item.get("id", ""),
                "question_type": classify_question(qa["question"]),
                "topics": ";".join(item.get("_topics") or classify_topics(item_text(item))),
            }
        )

    no_answer_templates = [
        "What was the company CEO's total compensation in fiscal year 1999?",
        "What was the exact carbon emissions total reported for 2030?",
        "How many employees worked in the cybersecurity division in 2001?",
        "What was the monthly advertising spend for January 2015?",
        "Which supplier had the largest invoice in the fourth quarter?",
        "What was the average daily website traffic in 2024?",
        "How much revenue came from the augmented reality product line in 1998?",
        "What was the company's Bitcoin treasury balance in 2006?",
        "What was the warranty claim count by month in 2035?",
        "Which individual customer generated the most sales in 2012?",
        "What was the exact market share in Kazakhstan in 2003?",
        "How many support tickets were closed in the European cloud segment?",
        "What was the value of office furniture purchased in July 2011?",
        "What was the annual cafeteria expense per employee?",
        "How much cash was held in Russian rubles at year end?",
        "What was the revenue from drone delivery services in 2004?",
        "What was the number of mobile app downloads in fiscal 2010?",
        "How much debt was issued specifically for quantum computing projects?",
        "What was the profit margin of the Latin America retail kiosk segment?",
        "What was the daily fuel cost for the CEO's aircraft?",
        "How much sales tax was collected in Alaska in March?",
        "What was the exact spend on influencer marketing in 2009?",
        "How many patents were filed by the finance department?",
        "What was the value of inventory damaged by hurricanes in 2040?",
        "What was the customer churn rate for the premium subscription tier?",
    ]
    for index in range(no_answer_count):
        item = items[index % len(items)]
        rows.append(
            {
                "question": no_answer_templates[index % len(no_answer_templates)],
                "ground_truth": "NOT_ANSWERABLE",
                "answerable": "false",
                "source_id": item.get("id", ""),
                "question_type": "no_answer",
                "topics": "none",
            }
        )

    return rows[:total]


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare a focused FinQA subset for a financial-metrics RAG project.")
    parser.add_argument("--data-dir", default="data", type=Path)
    parser.add_argument("--target-docs", default=320, type=int)
    parser.add_argument("--distractors", default=80, type=int)
    parser.add_argument("--eval-total", default=120, type=int)
    parser.add_argument("--no-answer", default=25, type=int)
    args = parser.parse_args()

    all_items = []
    for split in ["train", "dev", "test"]:
        for item in load_json(args.data_dir / f"{split}.json"):
            item["_split"] = split
            all_items.append(item)

    eligible = [item for item in all_items if has_table_and_text(item)]
    focused = dedupe_best_by_fragment([item for item in eligible if classify_topics(item_text(item))])
    selected = select_balanced(focused, args.target_docs)
    selected_fragments = {fragment_key(item) for item in selected}

    distractor_pool = []
    for item in eligible:
        if fragment_key(item) in selected_fragments:
            continue
        text = item_text(item)
        if contains_any(text, DISTRACTOR_TERMS) and not classify_topics(text):
            item["_topics"] = []
            item["_score"] = sum(1 for term in DISTRACTOR_TERMS if term in text)
            distractor_pool.append(item)

    distractor_pool = dedupe_best_by_fragment(distractor_pool)

    if len(distractor_pool) < args.distractors:
        for item in eligible:
            if fragment_key(item) not in selected_fragments and item not in distractor_pool:
                text = item_text(item)
                if contains_any(text, DISTRACTOR_TERMS):
                    item["_topics"] = classify_topics(text)
                    item["_score"] = score_item(item) // 2
                    distractor_pool.append(item)
                if len(distractor_pool) >= args.distractors:
                    break

    distractor_pool = dedupe_best_by_fragment(distractor_pool)

    distractors = sorted(distractor_pool, key=lambda x: (-x.get("_score", 0), x.get("id", "")))[: args.distractors]

    raw_docs_dir = args.data_dir / "raw_docs"
    if raw_docs_dir.exists():
        for path in raw_docs_dir.glob("*.txt"):
            path.unlink()

    manifest = []
    manifest.extend(write_documents(selected, raw_docs_dir, "target"))
    manifest.extend(write_documents(distractors, raw_docs_dir, "distractor"))

    processed_dir = args.data_dir / "processed"
    processed_dir.mkdir(parents=True, exist_ok=True)
    (processed_dir / "finqa_financial_targets.json").write_text(
        json.dumps(selected, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (processed_dir / "finqa_financial_distractors.json").write_text(
        json.dumps(distractors, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (processed_dir / "finqa_financial_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    eval_rows = build_eval_rows(selected, args.eval_total, args.no_answer)
    with (args.data_dir / "eval_dataset.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(
            file,
            fieldnames=["question", "ground_truth", "answerable", "source_id", "question_type", "topics"],
        )
        writer.writeheader()
        writer.writerows(eval_rows)

    topic_counts = {topic: 0 for topic in TOPICS}
    for item in selected:
        for topic in item.get("_topics") or []:
            topic_counts[topic] += 1

    summary = {
        "source_items": len(all_items),
        "eligible_with_table_and_text": len(eligible),
        "target_documents": len(selected),
        "distractor_documents": len(distractors),
        "raw_docs_total": len(manifest),
        "eval_questions_total": len(eval_rows),
        "eval_no_answer": sum(1 for row in eval_rows if row["answerable"] == "false"),
        "topic_counts": topic_counts,
    }
    (processed_dir / "finqa_financial_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
