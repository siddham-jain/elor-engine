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
    """Mock provider returning canned responses for testing and demos.

    Returns distinct responses for V1 (no learning) vs V2 (with learning
    context injected) so that demo scenarios can show measurable improvement.
    """

    # Class-level response templates — V1 is weaker, V2 is stronger
    _V1_GAP_RESPONSE = {
        "similarity_score": 58.0,
        "root_cause_match": 38.0,
        "evidence_coverage": 65.0,
        "identified_gaps": [
            "AI missed the migration rollback cause",
            "AI did not cite the wiki decision doc",
        ],
        "missing_evidence": ["wiki_arch_v2"],
    }

    _V2_GAP_RESPONSE = {
        "similarity_score": 82.0,
        "root_cause_match": 67.0,
        "evidence_coverage": 88.0,
        "identified_gaps": [],
        "missing_evidence": [],
    }

    _V1_REASONING_RESPONSE = {
        "answer": (
            "The v2.3 release was delayed due to a database migration issue "
            "discovered during final staging validation. The Platform Engineering "
            "team identified the problem and is working on a fix. The release has "
            "been rescheduled while the issue is resolved."
        ),
        "reasoning_steps": [
            {
                "step": 1,
                "description": "Reviewed Slack messages reporting migration issues during deployment.",
                "evidence_refs": ["slack_msg_1", "slack_msg_2"],
                "conclusion": "Team encountered database issues during the release window.",
            },
            {
                "step": 2,
                "description": "Cross-referenced with Jira ticket and git history.",
                "evidence_refs": ["jira_ORG_142", "git_commit_a1b2c3"],
                "conclusion": "Migration fix is in review and ready to merge.",
            },
        ],
        "confidence": 0.68,
    }

    _V2_REASONING_RESPONSE = {
        "answer": (
            "The v2.3 release was delayed by 3 days due to a race condition "
            "discovered in migration_042 during final staging validation. The "
            "billing schema migration script failed to acquire proper row-level "
            "locks when processing concurrent subscription updates, potentially "
            "causing billing discrepancies. Platform Engineering (Priya Sharma) "
            "identified and fixed the issue by adding row-level locking to the "
            "migration. The release was rescheduled from Friday June 9 to Monday "
            "June 12."
        ),
        "reasoning_steps": [
            {
                "step": 1,
                "description": "Examined Slack thread for initial report of the migration issue.",
                "evidence_refs": ["slack_msg_1", "slack_msg_2", "slack_msg_3"],
                "conclusion": "Race condition in migration_042 identified as root cause.",
            },
            {
                "step": 2,
                "description": "Retrieved and reviewed architecture decision document and Jira ticket.",
                "evidence_refs": ["wiki_arch_v2", "jira_ORG_142", "git_commit_a1b2c3"],
                "conclusion": "Confirmed row-level locking fix resolves the race condition.",
            },
        ],
        "confidence": 0.91,
    }

    def __init__(self) -> None:
        self._responses: dict[str, Any] = {
            "generate": "This is a canned mock response.",
            "embed": [[0.1] * 1536],
        }
        # Counters for demo scenario: gap scoring alternates V1→V2 per call,
        # reasoning alternates V1→V2 per call (no learning vs with learning)
        self._gap_scoring_call = 0
        self._reasoning_call = 0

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

        # Gap analysis detection: look for scoring rubric keywords
        if "similarity_score" in lower and "root_cause_match" in lower:
            # Alternate: 1st call = V1 scores, 2nd call = V2 scores
            self._gap_scoring_call += 1
            if self._gap_scoring_call % 2 == 0:
                return json.dumps(self._V2_GAP_RESPONSE)
            return json.dumps(self._V1_GAP_RESPONSE)

        # Reasoning call: distinguish V1 vs V2 by learning injection in system prompt
        if "previous learning" in lower or "apply these learnings" in lower:
            return json.dumps(self._V2_REASONING_RESPONSE)
        self._reasoning_call += 1
        return json.dumps(self._V1_REASONING_RESPONSE)

    async def embed(self, texts: list[str]) -> list[list[float]]:
        embed_response = self._responses["embed"]
        if callable(embed_response):
            return embed_response(texts)
        # Return a fixed embedding for each input text
        return [list(embed_response[0]) for _ in texts]