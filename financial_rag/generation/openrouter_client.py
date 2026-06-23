"""Thin wrapper around OpenRouter (OpenAI-compatible chat completions).

Mirrors :class:`GigaChatClient`'s ``chat`` interface so the rest of the system
(answer generation + HyDE) is agnostic to the backend. OpenRouter exposes many
models behind one OpenAI-compatible endpoint; the default here is
``deepseek/deepseek-v4-flash`` (override with ``OPENROUTER_MODEL``).
Credentials and model name come from the environment (see ``config.py``).
"""

from typing import Optional

from openai import OpenAI

from financial_rag.config import (
    MAX_OUTPUT_TOKENS,
    OPENROUTER_API_KEY,
    OPENROUTER_BASE_URL,
    OPENROUTER_MODEL,
    TEMPERATURE,
)


class OpenRouterClient:
    def __init__(self, model: str = OPENROUTER_MODEL):
        if not OPENROUTER_API_KEY:
            raise ValueError(
                "OPENROUTER_API_KEY is not set. Add your OpenRouter API key to "
                "the .env file (see .env.example)."
            )
        self.model = model
        self.client = OpenAI(
            api_key=OPENROUTER_API_KEY,
            base_url=OPENROUTER_BASE_URL,
        )

    def chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> str:
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = self.client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=temperature,
            max_tokens=max_tokens,
        )
        message = response.choices[0].message
        # Reasoning models (e.g. DeepSeek V4 Flash) may leave ``content`` empty and
        # expose only ``reasoning`` when the budget is spent on thinking; fall back
        # to it so callers always get text instead of a None ``.strip()`` crash.
        content = message.content
        if not content:
            content = getattr(message, "reasoning", None) or ""
        return content.strip()
