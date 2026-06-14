from __future__ import annotations

from fastapi import Request

from src.learning import LearningStore
from src.reasoning.providers import LLMProvider


def get_provider(request: Request) -> LLMProvider:
    """Return the app-level LLM provider singleton."""
    return request.app.state.provider


def get_learning_store(request: Request) -> LearningStore:
    """Return the app-level learning store singleton."""
    return request.app.state.learning_store


def get_chroma_client(request: Request):
    """Return the app-level ChromaDB client singleton."""
    return request.app.state.chroma_client
