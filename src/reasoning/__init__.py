"""Reasoning engine package."""

from __future__ import annotations

from src.reasoning.engine import generate_answer, parse_reasoning_response
from src.reasoning.providers import LLMProvider, OpenRouterProvider

__all__ = [
    "LLMProvider",
    "OpenRouterProvider",
    "get_provider",
    "generate_answer",
    "parse_reasoning_response",
]


def get_provider() -> LLMProvider:
    """Factory that returns the configured LLM provider.

    Always returns OpenRouterProvider. Raises a clear error if no API key
    is configured.
    """
    from src import config

    if not config.OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY is required but not set.")
    return OpenRouterProvider(
        api_key=config.OPENROUTER_API_KEY,
        base_url=config.OPENROUTER_BASE_URL,
        model=config.LLM_MODEL,
        embedding_model=config.EMBEDDING_MODEL,
    )