"""Prompt augmentation for injecting past learnings into reasoning context."""

from __future__ import annotations

from src.learning.store import LearningStore


def build_augmented_context(
    question_id: str,
    base_context: str,
    store: LearningStore,
) -> str:
    """Build an augmented context string by injecting previous learnings.

    Retrieves learning events for the given question and formats them into
    a structured block that is prepended to the base context.

    Args:
        question_id: The question identifier to look up learnings for.
        base_context: The original system prompt or context string.
        store: The LearningStore instance to query.

    Returns:
        Augmented context string with learnings injected, or the original
        base_context if no learnings exist for the question.
    """
    events = store.get_events_for_question(question_id)
    if not events:
        return base_context

    gaps: list[str] = []
    missing_evidence: list[str] = []
    for event in events:
        if event.missed_pattern:
            gaps.append(event.missed_pattern)
        if event.missed_evidence:
            missing_evidence.extend(event.missed_evidence)

    if not gaps and not missing_evidence:
        return base_context

    lines: list[str] = ["## Previous Learning"]
    lines.append("When answering this question before, you missed:")
    for gap in gaps:
        lines.append(f"- {gap}")

    if missing_evidence:
        lines.append("")
        evidence_str = ", ".join(missing_evidence)
        lines.append(f"Missing evidence: {evidence_str}")

    lines.append("")
    lines.append("Apply these learnings.")
    learning_block = "\n".join(lines)

    return f"{learning_block}\n\n{base_context}"
