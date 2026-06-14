"""Build LearningEvent objects from GapAnalysis results."""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

from src.models import GapAnalysis, LearningEvent


def build_learning_event(
    question_id: str,
    gap_analysis: GapAnalysis,
) -> LearningEvent:
    """Map a GapAnalysis into a LearningEvent for prompt augmentation.

    Derives the missed pattern from identified gaps, the missed evidence list
    from missing_evidence, and constructs a reasoning fix based on the gaps.

    Args:
        question_id: The question identifier this learning applies to.
        gap_analysis: The GapAnalysis result from V1 reasoning evaluation.

    Returns:
        A LearningEvent ready to be stored in a LearningStore.
    """
    missed_pattern = ""
    if gap_analysis.identified_gaps:
        missed_pattern = "; ".join(gap_analysis.identified_gaps)

    missed_evidence = list(gap_analysis.missing_evidence)

    reasoning_fix = ""
    if gap_analysis.identified_gaps:
        prescriptions: list[str] = []
        for gap in gap_analysis.identified_gaps:
            prescription = gap
            for prefix in ("AI did not ", "AI failed to ", "The AI did not "):
                if prescription.lower().startswith(prefix.lower()):
                    prescription = prescription[len(prefix):]
                    prescription = prescription[0].upper() + prescription[1:]
                    break
            prescriptions.append(prescription)
        reasoning_fix = (
            "Address the following: "
            + "; ".join(prescriptions)
            + "."
        )

    return LearningEvent(
        id=f"le_{uuid.uuid4().hex[:8]}",
        question_id=question_id,
        gap_analysis_id=gap_analysis.id,
        missed_pattern=missed_pattern,
        missed_evidence=missed_evidence,
        reasoning_fix=reasoning_fix,
        timestamp=datetime.now(timezone.utc),
    )
