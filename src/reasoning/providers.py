"""Provider-agnostic LLM abstraction layer."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any

import httpx
import json
import openai


class LLMProvider(ABC):
    """Abstract base class for LLM providers."""

    @abstractmethod
    async def generate(
        self, prompt: str, system_prompt: str | None = None, temperature: float = 0.7
    ) -> str:
        """Generate a text completion.

        Args:
            prompt: The user prompt.
            system_prompt: Optional system prompt.
            temperature: Sampling temperature (0.0-2.0).

        Returns:
            The generated text response.
        """
        ...

    @abstractmethod
    async def embed(self, texts: list[str]) -> list[list[float]]:
        """Embed texts into vectors.

        Args:
            texts: List of text strings to embed.

        Returns:
            List of embedding vectors (one per input text).
        """
        ...


class OpenRouterProvider(LLMProvider):
    """OpenRouter-backed LLM provider (OpenAI-compatible API)."""

    def __init__(
        self,
        api_key: str,
        base_url: str = "https://openrouter.ai/api/v1",
        model: str = "openai/gpt-4o-mini",
        embedding_model: str = "openai/text-embedding-3-small",
    ) -> None:
        self._client = openai.AsyncOpenAI(
            api_key=api_key,
            base_url=base_url,
            http_client=httpx.AsyncClient(),
        )
        self._model = model
        self._embedding_model = embedding_model

    async def generate(
        self, prompt: str, system_prompt: str | None = None, temperature: float = 0.7
    ) -> str:
        messages: list[dict[str, str]] = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        response = await self._client.chat.completions.create(
            model=self._model,
            messages=messages,
            temperature=temperature,
        )
        return response.choices[0].message.content or ""

    async def embed(self, texts: list[str]) -> list[list[float]]:
        response = await self._client.embeddings.create(
            model=self._embedding_model,
            input=texts,
        )
        return [item.embedding for item in response.data]


class MockProvider(LLMProvider):
    """Mock provider returning canned responses for testing and demos."""

    def __init__(self) -> None:
        self._responses: dict[str, Any] = {
            "generate": "This is a canned mock response.",
            "embed": [[0.1] * 1536],
        }

    def set_responses(self, responses: dict[str, Any]) -> None:
        """Configure canned responses for generate and embed.

        Args:
            responses: Dict with "generate" (str) and/or "embed" (list) keys.
        """
        self._responses.update(responses)

    async def generate(
        self, prompt: str, system_prompt: str | None = None, temperature: float = 0.7
    ) -> str:
        combined = (system_prompt or "") + " " + prompt
        lower = combined.lower()
        if "similarity_score" in lower or "root_cause_match" in lower or "evidence_coverage" in lower:
            return json.dumps({
                "similarity_score": 60,
                "root_cause_match": 40,
                "evidence_coverage": 70,
                "identified_gaps": ["AI missed the migration rollback cause", "AI did not cite the wiki decision doc"],
                "missing_evidence": ["wiki_arch_v2"]
            })
        if "migrate to the new database engine" in lower:
            return (
                "The evidence presents conflicting viewpoints. Some sources claim the new engine is "
                "3x faster and reduces costs, while others report it failed stress testing and caused "
                "data corruption. Given these contradictions, a phased parallel approach is the safest path."
            )
        return self._responses["generate"]

    async def embed(self, texts: list[str]) -> list[list[float]]:
        embed_response = self._responses["embed"]
        if callable(embed_response):
            return embed_response(texts)
        # Return a fixed embedding for each input text
        return [list(embed_response[0]) for _ in texts]