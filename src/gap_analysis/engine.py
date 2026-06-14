"""Gap analysis engine with LLM-as-judge scoring."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from src.gap_analysis.scoring_prompt import (
    SCORING_SYSTEM_PROMPT,
    build_scoring_prompt,
    validate_scoring_output,
)
from src.models import Answer, GapAnalysis, HumanAnswer, Metrics
from src.reasoning.providers import LLMProvider


def _new_id() -> str:
    """Generate a short unique identifier."""
    return uuid.uuid4().hex[:12]


def _median(values: list[float]) -> float:
    """Return the median of a list of numbers."""
    sorted_values = sorted(values)
    n = len(sorted_values)
    if n == 0:
        return 0.0
    if n % 2 == 1:
        return sorted_values[n // 2]
    return (sorted_values[n // 2 - 1] + sorted_values[n // 2]) / 2.0


def _union_lists(lists: list[list[str]]) -> list[str]:
    """Return the union of multiple string lists, preserving order of first appearance."""
    seen: set[str] = set()
    result: list[str] = []
    for lst in lists:
        for item in lst:
            if item not in seen:
                seen.add(item)
                result.append(item)
    return result


async def analyze_gap(
    question: str,
    ai_answer: Answer,
    human_answer: HumanAnswer,
    evidence_sources: list[str],
    provider: LLMProvider,
) -> GapAnalysis:
    """Run LLM-as-judge scoring with 3-run median for deterministic metrics.

    Args:
        question: The organizational question being answered.
        ai_answer: The AI-generated answer to evaluate.
        human_answer: The human expert's ground-truth answer.
        evidence_sources: List of source IDs the expert cited.
        provider: LLM provider for scoring.

    Returns:
        GapAnalysis with median scores and unioned gap lists.
    """
    scoring_prompt = build_scoring_prompt(
        question=question,
        ai_answer=ai_answer.text,
        human_answer=human_answer.text,
        evidence_sources=evidence_sources,
    )

    # Collect 3 runs for median/union stability
    runs: list[dict[str, Any]] = []
    max_retries = 2
    for _ in range(3):
        for attempt in range(max_retries):
            try:
                raw_response = await provider.generate(
                    prompt=scoring_prompt,
                    system_prompt=SCORING_SYSTEM_PROMPT,
                    temperature=0.0,
                )
                parsed = validate_scoring_output(raw_response)
                runs.append(parsed)
                break
            except Exception:
                if attempt == max_retries - 1:
                    # Fallback: use default scores on repeated failure
                    runs.append({
                        "similarity_score": 50.0,
                        "root_cause_match": 50.0,
                        "evidence_coverage": 50.0,
                        "identified_gaps": ["Scoring parse failed — using fallback scores"],
                        "missing_evidence": [],
                    })

    # Median for each numeric metric
    similarity_scores = [run["similarity_score"] for run in runs]
    root_cause_scores = [run["root_cause_match"] for run in runs]
    evidence_scores = [run["evidence_coverage"] for run in runs]

    # Union for gap lists
    all_identified_gaps = [run["identified_gaps"] for run in runs]
    all_missing_evidence = [run["missing_evidence"] for run in runs]

    return GapAnalysis(
        id=_new_id(),
        answer_id=ai_answer.id,
        human_answer_id=human_answer.id,
        similarity_score=_median(similarity_scores),
        root_cause_match=_median(root_cause_scores),
        evidence_coverage=_median(evidence_scores),
        identified_gaps=_union_lists(all_identified_gaps),
        missing_evidence=_union_lists(all_missing_evidence),
        timestamp=datetime.now(),
    )


def compute_metrics(analysis: GapAnalysis) -> Metrics:
    """Convert a GapAnalysis into dashboard-friendly Metrics.

    Args:
        analysis: The gap analysis result to convert.

    Returns:
        Metrics model with version tracking for dashboard display.
    """
    return Metrics(
        id=_new_id(),
        question_id=analysis.answer_id,
        similarity_score=analysis.similarity_score,
        root_cause_match=analysis.root_cause_match,
        evidence_coverage=analysis.evidence_coverage,
        version=1,
        timestamp=analysis.timestamp,
    )
