from __future__ import annotations

from datetime import datetime
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


SourceType = Literal["slack", "jira", "wiki", "git"]


class Question(BaseModel):
    """A question from the Slack-style organizational feed."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "q_001",
                "text": "Why did the market-making strategy miss 847 fills during the June 3rd market open?",
                "source": "slack",
                "timestamp": "2026-06-01T10:00:00",
            }
        }
    )

    id: str
    text: str
    source: SourceType
    timestamp: datetime


class EvidenceChunk(BaseModel):
    """A retrieved piece of evidence from one organizational source."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "chunk_001",
                "text": "The database migration was rolled back after discovering foreign key conflicts.",
                "source_type": "wiki",
                "source_id": "wiki_arch_v2",
                "metadata": {"scenario_id": "scenario_01"},
            }
        }
    )

    id: str
    text: str
    source_type: SourceType
    source_id: str
    metadata: dict = Field(default_factory=dict)


class ReasoningStep(BaseModel):
    """One step in the multi-step reasoning chain."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "step_number": 1,
                "description": "Examined Slack messages reporting DB errors during deployment.",
                "evidence_refs": ["slack_msg_1", "slack_msg_2"],
                "intermediate_conclusion": "Team encountered database issues during the release window.",
            }
        }
    )

    step_number: int
    description: str
    evidence_refs: list[str]
    intermediate_conclusion: str


class Answer(BaseModel):
    """AI-generated answer with a full reasoning trace."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "ans_001",
                "question_id": "q_001",
                "text": "The strategy missed fills due to increased latency on the market data feed path.",
                "reasoning_trace": [
                    {
                        "step_number": 1,
                        "description": "Reviewed Slack thread.",
                        "evidence_refs": ["slack_msg_1"],
                        "intermediate_conclusion": "DB errors reported.",
                    }
                ],
                "evidence_used": [],
                "confidence": 0.85,
                "version": 1,
                "timestamp": "2026-06-01T10:05:00",
            }
        }
    )

    id: str
    question_id: str
    text: str
    reasoning_trace: list[ReasoningStep]
    evidence_used: list[EvidenceChunk]
    confidence: Annotated[float, Field(ge=0.0, le=1.0)]
    version: int
    timestamp: datetime


class HumanAnswer(BaseModel):
    """Expert ground-truth answer for comparison."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "ha_001",
                "question_id": "q_001",
                "text": "The market-making strategy missed 847 fills because a network switch configuration change introduced 15ms of added latency on the market data path. The QoS policy was incorrectly set to prioritize management traffic over NASDAQ feed data.",
                "cited_sources": ["slack_msg_1", "wiki_arch_v2", "jira_ORG_142"],
                "timestamp": "2026-06-01T11:00:00",
            }
        }
    )

    id: str
    question_id: str
    text: str
    cited_sources: list[str]
    timestamp: datetime


class GapAnalysis(BaseModel):
    """LLM-as-judge comparison between AI answer and human expert answer."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "ga_001",
                "answer_id": "ans_001",
                "human_answer_id": "ha_001",
                "similarity_score": 72.5,
                "root_cause_match": 65.0,
                "evidence_coverage": 80.0,
                "identified_gaps": [
                    "AI did not mention the foreign key constraint conflict",
                    "AI missed the manual intervention step",
                ],
                "missing_evidence": ["wiki_arch_v2"],
                "timestamp": "2026-06-01T10:10:00",
            }
        }
    )

    id: str
    answer_id: str
    human_answer_id: str
    similarity_score: Annotated[float, Field(ge=0.0, le=100.0)]
    root_cause_match: Annotated[float, Field(ge=0.0, le=100.0)]
    evidence_coverage: Annotated[float, Field(ge=0.0, le=100.0)]
    identified_gaps: list[str]
    missing_evidence: list[str]
    timestamp: datetime


class LearningEvent(BaseModel):
    """Captured learning from a gap analysis to be injected into future reasoning."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "le_001",
                "question_id": "q_001",
                "gap_analysis_id": "ga_001",
                "missed_pattern": "AI tends to miss architecture decision documents when reasoning about delays.",
                "missed_evidence": ["wiki_arch_v2"],
                "reasoning_fix": "When investigating latency issues, always check recent network infrastructure changes and QoS configurations.",
                "timestamp": "2026-06-01T10:15:00",
            }
        }
    )

    id: str
    question_id: str
    gap_analysis_id: str
    missed_pattern: str
    missed_evidence: list[str]
    reasoning_fix: str
    timestamp: datetime


class Metrics(BaseModel):
    """Per-question scoring metrics for dashboard tracking."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "id": "met_001",
                "question_id": "q_001",
                "similarity_score": 72.5,
                "root_cause_match": 65.0,
                "evidence_coverage": 80.0,
                "version": 1,
                "timestamp": "2026-06-01T10:10:00",
            }
        }
    )

    id: str
    question_id: str
    similarity_score: Annotated[float, Field(ge=0.0, le=100.0)]
    root_cause_match: Annotated[float, Field(ge=0.0, le=100.0)]
    evidence_coverage: Annotated[float, Field(ge=0.0, le=100.0)]
    version: int
    timestamp: datetime