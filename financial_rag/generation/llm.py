"""LLM client factory.

Selects the chat backend used for answer generation and HyDE based on
``LLM_PROVIDER`` (``gigachat`` or ``openrouter``). Both clients expose the same
``chat(prompt, system_prompt, temperature, max_tokens) -> str`` interface, so
callers stay backend-agnostic.
"""

from financial_rag.config import LLM_PROVIDER


def get_llm_client(provider: str = LLM_PROVIDER):
    """Return a configured chat client for the requested provider."""
    provider = (provider or "").lower()

    if provider == "gigachat":
        from financial_rag.generation.gigachat_client import GigaChatClient

        return GigaChatClient()

    if provider == "openrouter":
        try:
            from financial_rag.generation.openrouter_client import OpenRouterClient
        except ImportError as exc:  # openai not installed
            raise ImportError(
                "The 'openai' package is required for LLM_PROVIDER=openrouter. "
                "Install it with `pip install openai` (or `pip install -r requirements.txt`)."
            ) from exc

        return OpenRouterClient()

    raise ValueError(
        f"Unknown LLM_PROVIDER {provider!r}. Use 'gigachat' or 'openrouter'."
    )
