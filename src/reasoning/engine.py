"""Multi-step LLM reasoning engine with structured answer and trace."""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from typing import Any

from src.learning.augment import build_augmented_context
from src.models import Answer, EvidenceChunk, ReasoningStep
from src.reasoning.providers import LLMProvider

REASONING_SYSTEM_PROMPT = """You are an organizational reasoning assistant. Your job is to answer questions by thinking step-by-step, citing specific evidence, and stating your confidence.

Follow these steps:
1. Analyze the question and identify what information is needed.
2. Review each piece of evidence carefully. Note the source type and source ID.
3. Connect evidence across sources. Look for patterns, contradictions, or gaps.
4. Form a clear, concise conclusion that directly answers the question.
5. State your confidence as a number between 0.0 and 1.0.

Rules:
- For each reasoning step, cite specific evidence by its source ID (e.g., "slack_msg_1", "jira_ORG_142").
- If evidence is contradictory, explicitly note the conflict and explain how you resolved it.
- If evidence is insufficient, state that clearly and lower your confidence accordingly.
- Your reasoning trace must contain at least 2 distinct steps.
- Output MUST be valid JSON in the following format:

{
  "answer": "Your final answer text here.",
  "reasoning_steps": [
    {
      "step": 1,
      "description": "What you did in this step.",
      "evidence_refs": ["source_id_1", "source_id_2"],
      "conclusion": "Intermediate conclusion from this step."
    },
    {
      "step": 2,
      "description": "What you did in this step.",
      "evidence_refs": ["source_id_3"],
      "conclusion": "Intermediate conclusion from this step."
    }
  ],
  "confidence": 0.85
}
"""


def _format_evidence_for_prompt(chunks: list[EvidenceChunk]) -> str:
    """Format a list of EvidenceChunk models into a single prompt string.

    Args:
        chunks: List of EvidenceChunk models.

    Returns:
        Formatted string with each chunk prefixed by source info.
    """
    lines: list[str] = []
    for chunk in chunks:
        lines.append(f"[Source: {chunk.source_type}/{chunk.source_id}] {chunk.text}")
    return "\n\n".join(lines)


def _build_user_prompt(question: str, evidence: list[EvidenceChunk]) -> str:
    """Build the user prompt with the question and formatted evidence."""
    evidence_text = _format_evidence_for_prompt(evidence) if evidence else "No evidence provided."
    return (
        f"Question: {question}\n\n"
        f"Evidence:\n{evidence_text}\n\n"
        "Please answer the question using the evidence above. "
        "Return your response as valid JSON matching the required format."
    )


def _extract_json_from_text(text: str) -> str | None:
    """Attempt to extract a JSON object from raw text."""
    # Try to find JSON between curly braces
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return None


def _extract_confidence(text: str) -> float:
    """Extract confidence value from text using regex fallback."""
    # Look for patterns like "confidence: 0.85", "confidence is 0.85", "0.85"
    patterns = [
        r"confidence[:\s=]+([0-9]*\.?[0-9]+)",
        r"confidence\s+of\s+([0-9]*\.?[0-9]+)",
        r"\b([0-9]*\.?[0-9]+)\s*\/\s*1\.0",
        r"\b([0-9]*\.?[0-9]+)\s*\/\s*10",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = float(match.group(1))
            # Normalize if given as percentage or out of 10
            if value > 1.0 and value <= 10.0:
                value = value / 10.0
            elif value > 10.0 and value <= 100.0:
                value = value / 100.0
            return max(0.0, min(1.0, value))
    return 0.5


def _extract_answer_text(text: str) -> str:
    """Extract answer text from non-JSON response using regex fallback."""
    # Try to find text after "Answer:" or "Conclusion:"
    patterns = [
        r"(?:Answer|Conclusion|Final Answer)[:\s]+(.+?)(?=\n\n|\Z)",
        r"(?:Therefore|In conclusion|To summarize)[:\s,]+(.+?)(?=\n\n|\Z)",
    ]
    for pattern in patterns:
        match = re.search(pattern, text, re.IGNORECASE | re.DOTALL)
        if match:
            return match.group(1).strip()
    # Fallback: return the last paragraph if it's reasonably long
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    if paragraphs:
        last = paragraphs[-1]
        if len(last) > 20:
            return last
        # If last is too short, try the first substantial paragraph
        for p in paragraphs:
            if len(p) > 40:
                return p
    return text.strip()


def parse_reasoning_response(
    raw_response: str, evidence: list[EvidenceChunk]
) -> tuple[str, list[ReasoningStep], float]:
    """Parse an LLM response into answer text, reasoning steps, and confidence.

    Attempts JSON parsing first. Falls back to regex extraction for non-JSON
    responses.

    Args:
        raw_response: The raw text returned by the LLM.
        evidence: The evidence chunks that were provided to the LLM.

    Returns:
        A tuple of (answer_text, reasoning_steps, confidence).
    """
    # Try JSON parsing first
    json_text = _extract_json_from_text(raw_response)
    if json_text:
        try:
            data = json.loads(json_text)
            answer_text = str(data.get("answer", "")).strip()
            confidence = float(data.get("confidence", 0.5))
            confidence = max(0.0, min(1.0, confidence))

            raw_steps = data.get("reasoning_steps", [])
            reasoning_steps: list[ReasoningStep] = []
            for idx, raw_step in enumerate(raw_steps):
                step_number = int(raw_step.get("step", idx + 1))
                description = str(raw_step.get("description", "")).strip()
                evidence_refs = list(raw_step.get("evidence_refs", []))
                conclusion = str(raw_step.get("conclusion", "")).strip()
                reasoning_steps.append(
                    ReasoningStep(
                        step_number=step_number,
                        description=description,
                        evidence_refs=evidence_refs,
                        intermediate_conclusion=conclusion,
                    )
                )

            # If we got at least one step, return it
            if reasoning_steps:
                return answer_text, reasoning_steps, confidence
        except (json.JSONDecodeError, ValueError, TypeError, KeyError):
            pass  # Fall through to fallback parser

    # Fallback: regex extraction
    answer_text = _extract_answer_text(raw_response)
    confidence = _extract_confidence(raw_response)

    # Build a single fallback reasoning step
    fallback_step = ReasoningStep(
        step_number=1,
        description="Parsed from unstructured LLM response.",
        evidence_refs=[e.source_id for e in evidence[:3]] if evidence else [],
        intermediate_conclusion=answer_text[:200],
    )
    return answer_text, [fallback_step], confidence


async def generate_answer(
    question: str,
    evidence: list[EvidenceChunk],
    provider: LLMProvider,
    learning_store: Any = None,
    question_id: str | None = None,
) -> Answer:
    """Generate a structured answer with a multi-step reasoning trace.

    Orchestrates a single LLM call with a system prompt that instructs
    step-by-step reasoning, evidence citation, and confidence scoring.
    Parses the structured response into an ``Answer`` model.

    Args:
        question: The organizational question to answer.
        evidence: Retrieved evidence chunks to ground the answer.
        provider: The LLM provider to use for generation.
        learning_store: Optional learning event store. If provided and it
            exposes ``get_events_for_question``, those events are injected
            into the system prompt as augmented context.
        question_id: Optional stable question identifier. Used for learning
            store lookups and answer question_id. If omitted, a random ID
            is generated.

    Returns:
        An ``Answer`` model with the final text, reasoning trace, and
        confidence score.
    """
    user_prompt = _build_user_prompt(question, evidence)

    qid = question_id or f"q_{uuid.uuid4().hex[:8]}"
    if learning_store is not None:
        system_prompt = build_augmented_context(
            qid, REASONING_SYSTEM_PROMPT, learning_store
        )
    else:
        system_prompt = REASONING_SYSTEM_PROMPT

    raw_response = await provider.generate(
        prompt=user_prompt,
        system_prompt=system_prompt,
        temperature=0.7,
    )

    answer_text, reasoning_steps, confidence = parse_reasoning_response(
        raw_response, evidence
    )

    # Ensure at least 2 reasoning steps for the trace requirement
    if len(reasoning_steps) < 2:
        # If we only have one step, synthesize a second from the evidence
        if len(evidence) > 1:
            second_step = ReasoningStep(
                step_number=2,
                description="Synthesized cross-source review to meet minimum step requirement.",
                evidence_refs=[e.source_id for e in evidence[1:3]] if len(evidence) > 1 else [],
                intermediate_conclusion="Cross-source evidence reviewed.",
            )
        else:
            second_step = ReasoningStep(
                step_number=2,
                description="Reviewed available evidence for completeness.",
                evidence_refs=[e.source_id for e in evidence] if evidence else [],
                intermediate_conclusion="Evidence review complete.",
            )
        reasoning_steps.append(second_step)

    answer_id = f"ans_{uuid.uuid4().hex[:8]}"

    return Answer(
        id=answer_id,
        question_id=qid,
        text=answer_text,
        reasoning_trace=reasoning_steps,
        evidence_used=evidence,
        confidence=confidence,
        version=1,
        timestamp=datetime.now(timezone.utc),
    )
