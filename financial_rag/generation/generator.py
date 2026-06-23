"""Answer generation grounded on retrieved sources.

Uses whichever LLM backend ``LLM_PROVIDER`` selects (GigaChat or OpenRouter).
"""

from typing import List

from financial_rag.generation.llm import get_llm_client
from financial_rag.generation.prompts import SYSTEM_PROMPT, build_answer_prompt
from financial_rag.schemas import RAGAnswer, RetrievedChunk


class AnswerGenerator:
    def __init__(self, client=None):
        self.client = client or get_llm_client()

    def generate(self, question: str, sources: List[RetrievedChunk]) -> RAGAnswer:
        prompt = build_answer_prompt(question=question, sources=sources)
        answer_text = self.client.chat(prompt=prompt, system_prompt=SYSTEM_PROMPT)
        return RAGAnswer(question=question, answer=answer_text, sources=sources)
