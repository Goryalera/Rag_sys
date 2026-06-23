"""Prompt templates and context formatting for answer generation and HyDE."""

from typing import List

from financial_rag.schemas import RetrievedChunk

SYSTEM_PROMPT = """
Ты RAG-ассистент для анализа финансовых показателей компаний.

Правила:
1. Отвечай только на основе предоставленного контекста.
2. Не используй внешние знания.
3. Если ответа нет в контексте, скажи: "В документах нет достаточно информации для ответа."
4. Не выдумывай факты, даты, суммы, компании и условия.
5. Для числовых вопросов показывай краткий расчет, если он следует из контекста.
6. В конце ответа укажи использованные источники.
7. Отвечай структурированно и понятно.
"""


ANSWER_PROMPT_TEMPLATE = """
Контекст:
{context}

Вопрос пользователя:
{question}

Сформируй ответ на русском языке.
Если в контексте есть противоречия, укажи это.
Если информации недостаточно, честно скажи об этом.

Ответ:
"""


HYDE_PROMPT_TEMPLATE = """
Сгенерируй короткий гипотетический фрагмент финансового отчета,
который мог бы содержать ответ на вопрос пользователя.

Не отвечай пользователю напрямую.
Не добавляй вводные фразы.
Пиши как фрагмент делового финансового документа.

Вопрос:
{question}

Гипотетический фрагмент:
"""


def build_context_block(sources: List[RetrievedChunk]) -> str:
    blocks = []
    for i, source in enumerate(sources, start=1):
        metadata = source.metadata
        block = f"""
[Источник {i}]
Файл: {metadata.get("source", "unknown")}
FinQA ID: {metadata.get("finqa_id", "")}
Компания: {metadata.get("company", "")}
Год: {metadata.get("year", "")}
Страница: {metadata.get("page", "unknown")}
Темы: {metadata.get("topics", [])}

Текст:
{source.text}
"""
        blocks.append(block)
    return "\n\n".join(blocks)


def build_answer_prompt(question: str, sources: List[RetrievedChunk]) -> str:
    return ANSWER_PROMPT_TEMPLATE.format(
        context=build_context_block(sources),
        question=question,
    )


def build_hyde_prompt(question: str) -> str:
    return HYDE_PROMPT_TEMPLATE.format(question=question)
