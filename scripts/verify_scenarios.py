#!/usr/bin/env python3
"""Validate all scenario JSON files have required fields and structure."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REQUIRED_TOP_LEVEL_FIELDS = {"scenario_id", "question", "expert_answer"}
REQUIRED_EXPERT_FIELDS = {"text", "cited_sources", "root_cause"}
REQUIRED_SOURCE_FIELDS = {
    "slack_threads": {"source_id", "channel", "author", "timestamp", "content"},
    "jira_tickets": {"source_id", "ticket_key", "summary", "status", "assignee", "priority", "created"},
    "wiki_docs": {"source_id", "title", "author", "last_modified", "content"},
    "git_commits": {"source_id", "hash", "author", "timestamp", "message", "files_changed", "branch"},
}


def validate_scenario(path: Path) -> list[str]:
    """Validate a single scenario JSON file. Returns list of error messages."""
    errors: list[str] = []

    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except json.JSONDecodeError as e:
        return [f"Invalid JSON: {e}"]
    except Exception as e:
        return [f"Cannot read file: {e}"]

    if not isinstance(data, dict):
        return ["Root must be a JSON object"]

    # Top-level fields
    missing_top = REQUIRED_TOP_LEVEL_FIELDS - set(data.keys())
    if missing_top:
        errors.append(f"Missing top-level fields: {sorted(missing_top)}")

    # Expert answer
    expert = data.get("expert_answer")
    if expert is not None:
        if not isinstance(expert, dict):
            errors.append("expert_answer must be an object")
        else:
            missing_expert = REQUIRED_EXPERT_FIELDS - set(expert.keys())
            if missing_expert:
                errors.append(f"Missing expert_answer fields: {sorted(missing_expert)}")
            if "cited_sources" in expert and not isinstance(expert["cited_sources"], list):
                errors.append("expert_answer.cited_sources must be a list")
            if "cited_sources" in expert and any(not isinstance(s, str) for s in expert.get("cited_sources", [])):
                errors.append("expert_answer.cited_sources must contain only strings")

    # Source arrays (optional but validated if present)
    for key, required in REQUIRED_SOURCE_FIELDS.items():
        items = data.get(key)
        if items is None:
            continue
        if not isinstance(items, list):
            errors.append(f"{key} must be a list")
            continue
        for i, item in enumerate(items):
            if not isinstance(item, dict):
                errors.append(f"{key}[{i}] must be an object")
                continue
            missing = required - set(item.keys())
            if missing:
                errors.append(f"{key}[{i}] missing fields: {sorted(missing)}")

    return errors


def main() -> int:
    """Run validation across all scenario files."""
    parser = argparse.ArgumentParser(description="Validate scenario JSON files")
    parser.add_argument(
        "--path",
        type=str,
        default="data/scenarios",
        help="Directory containing scenario JSON files (default: data/scenarios)",
    )
    args = parser.parse_args()

    scenarios_dir = Path(args.path)
    if not scenarios_dir.exists():
        print(f"ERROR: Directory not found: {scenarios_dir}")
        return 1

    scenario_files = sorted(scenarios_dir.glob("scenario_*.json"))
    if not scenario_files:
        print(f"ERROR: No scenario_*.json files found in {scenarios_dir}")
        return 1

    print(f"Validating {len(scenario_files)} scenario file(s) in {scenarios_dir}")
    print("=" * 60)

    total_errors = 0
    passed = 0
    failed = 0

    for path in scenario_files:
        errors = validate_scenario(path)
        if errors:
            failed += 1
            total_errors += len(errors)
            print(f"\nFAIL: {path.name}")
            for err in errors:
                print(f"  - {err}")
        else:
            passed += 1
            print(f"PASS: {path.name}")

    print("\n" + "=" * 60)
    print(f"Results: {passed} passed, {failed} failed, {total_errors} total error(s)")

    if failed > 0:
        print("\nValidation FAILED.")
        return 1

    print("\nValidation PASSED.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
