"""LLM-as-judge scoring rubric for gap analysis."""

from __future__ import annotations

import json
import re
from typing import Any


SCORING_SYSTEM_PROMPT = """You are an objective evaluator comparing an AI-generated answer against a human expert answer.

Your task is to assess how well the AI answer reasoning traces through the evidence to reach the same conclusion as the expert.

## Metrics

Define each metric precisely:

**similarity_score** (0-100): How semantically similar is the AI's overall conclusion to the expert's conclusion?
- 0 = completely different conclusions
- 50 = partially aligned but missing key elements
- 100 = identical conclusions

**root_cause_match** (0-100): Did the AI identify the same root cause as the expert?
- 0 = missed the root cause entirely, identified a different cause
- 50 = identified a related but not the primary cause
- 100 = exact root cause match

**evidence_coverage** (0-100): What percentage of the sources the expert cited did the AI also use?
- Calculate as: (number of expert sources cited by AI / total expert cited sources) * 100
- 0 = AI cited none of the expert's sources
- 100 = AI cited all of the expert's sources

## Output Format

Return a JSON object with exactly these fields:
{
    "similarity_score": <float 0-100>,
    "root_cause_match": <float 0-100>,
    "evidence_coverage": <float 0-100>,
    "identified_gaps": [<string>, ...],
    "missing_evidence": [<string>, ...]
}

- identified_gaps: list of specific gaps in the AI's reasoning (what it missed or got wrong)
- missing_evidence: list of source IDs the AI should have cited but didn't

## Few-Shot Example 1

Question: "Why was release v2.3 delayed by 3 days?"

Expert Answer: "The release was delayed due to a database migration rollback. The migration script conflicted with existing foreign key constraints in the production schema, requiring manual intervention and a rollback of the entire migration. This was compounded by insufficient testing on the staging environment which didn't have production-like data volumes."
Expert Cited Sources: ["slack_msg_1", "wiki_arch_v2", "jira_ORG_142"]

AI Answer: "The release was delayed because of database issues. The migration had problems that caused the team to roll back and fix things before proceeding."

AI Cited Sources: ["slack_msg_1"]

Scoring:
{
    "similarity_score": 45,
    "root_cause_match": 40,
    "evidence_coverage": 33,
    "identified_gaps": [
        "AI identified 'database issues' but did not specify the migration rollback as the root cause",
        "AI did not mention the foreign key constraint conflict that caused the rollback",
        "AI did not mention the insufficient staging environment testing issue"
    ],
    "missing_evidence": ["wiki_arch_v2", "jira_ORG_142"]
}

## Few-Shot Example 2

Question: "Why did the Orbital service experience downtime last week?"

Expert Answer: "The Orbital service went down due to a cascade failure. The primary database became unresponsive after a routine maintenance window. The backup failover mechanism failed because the replication lag had grown beyond the configured threshold during the maintenance window. This was a known architectural weakness that the team had deferred fixing."
Expert Cited Sources: ["jira_ORB_101", "wiki_orbital_arch", "git_commit_abc123"]

AI Answer: "The Orbital service downtime was caused by a database failure during maintenance. The failover system couldn't handle the replication lag issue that built up during the window. This matches the known architectural weakness the team had documented."

AI Cited Sources: ["jira_ORB_101", "wiki_orbital_arch", "git_commit_abc123"]

Scoring:
{
    "similarity_score": 92,
    "root_cause_match": 95,
    "evidence_coverage": 100,
    "identified_gaps": [
        "Minor: AI could have been more specific about the 'routine maintenance window' trigger"
    ],
    "missing_evidence": []
}

## Important

- Score honestly based on the evidence provided
- Do not assume information not present in the answers or source lists
- Be precise with scores: 85 not 80-90, use the middle of the range you think applies
- Keep identified_gaps concrete and actionable, not vague"""


def build_scoring_prompt(
    question: str,
    ai_answer: str,
    human_answer: str,
    evidence_sources: list[str],
) -> str:
    """Build the full scoring prompt with question, answers, and sources.

    Args:
        question: The organizational question being answered.
        ai_answer: The AI-generated answer with reasoning.
        human_answer: The human expert's answer as ground truth.
        evidence_sources: List of source IDs the expert cited.

    Returns:
        A formatted prompt string for the LLM judge.
    """
    sources_str = ", ".join(f'"{s}"' for s in evidence_sources) if evidence_sources else "none"
    return f"""Question: {question}

Expert Answer: {human_answer}
Expert Cited Sources: [{sources_str}]

AI Answer: {ai_answer}

Please evaluate the AI answer against the expert answer using the criteria defined in your instructions. Return your evaluation as a JSON object."""


def _extract_json_from_text(text: str) -> str | None:
    """Attempt to extract a JSON object from raw text."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if match:
        return match.group(0)
    return None


def _fallback_parse_scoring(text: str) -> dict[str, Any]:
    """Fallback regex-based parser for malformed scoring JSON.

    Extracts numeric scores and string lists using regex patterns.
    """
    result: dict[str, Any] = {
        "similarity_score": 50.0,
        "root_cause_match": 50.0,
        "evidence_coverage": 50.0,
        "identified_gaps": [],
        "missing_evidence": [],
    }

    score_patterns = {
        "similarity_score": r"\"?similarity_score\"?\s*[:=]\s*([0-9]*\.?[0-9]+)",
        "root_cause_match": r"\"?root_cause_match\"?\s*[:=]\s*([0-9]*\.?[0-9]+)",
        "evidence_coverage": r"\"?evidence_coverage\"?\s*[:=]\s*([0-9]*\.?[0-9]+)",
    }
    for key, pattern in score_patterns.items():
        match = re.search(pattern, text, re.IGNORECASE)
        if match:
            value = float(match.group(1))
            result[key] = max(0.0, min(100.0, value))

    gaps_match = re.search(r"\"?identified_gaps\"?\s*:\s*\[(.*?)\]", text, re.DOTALL | re.IGNORECASE)
    if gaps_match:
        gaps_text = gaps_match.group(1)
        gaps = re.findall(r'"([^"]+)"', gaps_text)
        if gaps:
            result["identified_gaps"] = gaps

    missing_match = re.search(r"\"?missing_evidence\"?\s*:\s*\[(.*?)\]", text, re.DOTALL | re.IGNORECASE)
    if missing_match:
        missing_text = missing_match.group(1)
        missing = re.findall(r'"([^"]+)"', missing_text)
        if missing:
            result["missing_evidence"] = missing

    return result


def validate_scoring_output(raw_json: str) -> dict[str, Any]:
    """Parse and validate LLM scoring output.

    Attempts strict JSON parsing first. Falls back to regex extraction
    for malformed responses.

    Args:
        raw_json: Raw JSON string from LLM response.

    Returns:
        Parsed dictionary with validated scores.

    Raises:
        ValueError: If JSON is invalid and fallback also fails.
    """
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError:
        json_text = _extract_json_from_text(raw_json)
        if json_text:
            try:
                data = json.loads(json_text)
            except json.JSONDecodeError:
                data = _fallback_parse_scoring(raw_json)
        else:
            data = _fallback_parse_scoring(raw_json)

    required_keys = {"similarity_score", "root_cause_match", "evidence_coverage", "identified_gaps", "missing_evidence"}
    missing_keys = required_keys - set(data.keys())
    if missing_keys:
        raise ValueError(f"Missing required keys: {missing_keys}")

    score_keys = ["similarity_score", "root_cause_match", "evidence_coverage"]
    for key in score_keys:
        value = data[key]
        if not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number, got {type(value).__name__}")
        if not (0 <= value <= 100):
            raise ValueError(f"{key} must be between 0 and 100, got {value}")

    if not isinstance(data["identified_gaps"], list):
        raise ValueError("identified_gaps must be a list")
    if not isinstance(data["missing_evidence"], list):
        raise ValueError("missing_evidence must be a list")

    for item in data["identified_gaps"]:
        if not isinstance(item, str):
            raise ValueError("identified_gaps must contain only strings")
    for item in data["missing_evidence"]:
        if not isinstance(item, str):
            raise ValueError("missing_evidence must contain only strings")

    return data