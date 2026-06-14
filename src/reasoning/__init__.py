"""Reasoning engine package."""

from __future__ import annotations

from src.reasoning.engine import generate_answer, parse_reasoning_response
from src.reasoning.providers import LLMProvider, MockProvider, OpenRouterProvider

__all__ = [
    "LLMProvider",
    "MockProvider",
    "OpenRouterProvider",
    "get_provider",
    "generate_answer",
    "parse_reasoning_response",
]


def get_provider() -> LLMProvider:
    """Factory that returns the configured LLM provider.

    Reads the PROVIDER environment variable (default: "mock").
    Falls back to OpenRouterProvider when PROVIDER=openrouter and a real
    API key is available; otherwise returns MockProvider.
    """
    from src import config

    provider_name = config.PROVIDER

    if provider_name == "openrouter":
        if config.OPENROUTER_API_KEY:
            return OpenRouterProvider(
                api_key=config.OPENROUTER_API_KEY,
                base_url=config.OPENROUTER_BASE_URL,
                model=config.LLM_MODEL,
                embedding_model=config.EMBEDDING_MODEL,
            )
        # No API key — fall back to mock rather than raising
    return MockProvider()