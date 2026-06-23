"""Thin wrapper around the GigaChat API (GigaChat 2 Max).

Centralises authentication and the ``chat`` call so that both answer generation
and HyDE share a single configured client. Credentials and model name come from
the environment (see ``config.py``).
"""

from typing import List, Optional

from gigachat import GigaChat
from gigachat.models import Chat, Messages, MessagesRole

from financial_rag.config import (
    GIGACHAT_CREDENTIALS,
    GIGACHAT_MODEL,
    GIGACHAT_SCOPE,
    GIGACHAT_VERIFY_SSL_CERTS,
    MAX_OUTPUT_TOKENS,
    TEMPERATURE,
)


class GigaChatClient:
    def __init__(self, model: str = GIGACHAT_MODEL):
        if not GIGACHAT_CREDENTIALS:
            raise ValueError(
                "GIGACHAT_CREDENTIALS is not set. Add your GigaChat authorization "
                "key to the .env file (see .env.example)."
            )
        self.model = model
        self.client = GigaChat(
            credentials=GIGACHAT_CREDENTIALS,
            scope=GIGACHAT_SCOPE,
            model=model,
            verify_ssl_certs=GIGACHAT_VERIFY_SSL_CERTS,
        )

    def chat(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: float = TEMPERATURE,
        max_tokens: int = MAX_OUTPUT_TOKENS,
    ) -> str:
        messages: List[Messages] = []
        if system_prompt:
            messages.append(Messages(role=MessagesRole.SYSTEM, content=system_prompt))
        messages.append(Messages(role=MessagesRole.USER, content=prompt))

        response = self.client.chat(
            Chat(messages=messages, temperature=temperature, max_tokens=max_tokens)
        )
        return response.choices[0].message.content.strip()
