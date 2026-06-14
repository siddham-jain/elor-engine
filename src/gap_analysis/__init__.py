"""Gap analysis module for LLM-as-judge scoring."""

from src.gap_analysis.engine import analyze_gap, compute_metrics
from src.gap_analysis.scoring_prompt import (
    SCORING_SYSTEM_PROMPT,
    build_scoring_prompt,
    validate_scoring_output,
)

__all__ = [
    "SCORING_SYSTEM_PROMPT",
    "analyze_gap",
    "build_scoring_prompt",
    "compute_metrics",
    "validate_scoring_output",
]