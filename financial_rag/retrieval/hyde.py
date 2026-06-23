"""HyDE (Hypothetical Document Embeddings).

Given a user question, ask the configured LLM to draft a short hypothetical
report fragment that *would* answer it. Embedding that richer, domain-styled
text (alongside the original question) improves dense-retrieval recall compared
with embedding the bare question.
"""

from financial_rag.generation.llm import get_llm_client
from financial_rag.generation.prompts import build_hyde_prompt


class HyDEGenerator:
    def __init__(self, client=None):
        self.client = client or get_llm_client()

    def generate(self, question: str) -> str:
        prompt = build_hyde_prompt(question)
        return self.client.chat(prompt=prompt, max_tokens=250)
