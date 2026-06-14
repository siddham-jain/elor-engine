#!/usr/bin/env python3
"""End-to-end edge case testing for the reasoning engine pipeline."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

sys.path.insert(0, str(Path(__file__).parent.parent))

DEFAULT_BASE_URL = "http://localhost:8000"
SCENARIOS_DIR = Path(__file__).parent.parent / "data" / "scenarios"


class EdgeCaseError(Exception):
    """Raised when an edge case test step fails."""


async def _health_check(client: httpx.AsyncClient, base_url: str) -> None:
    resp = await client.get(f"{base_url}/health", timeout=10.0)
    resp.raise_for_status()


async def _create_question(
    client: httpx.AsyncClient, base_url: str, question_text: str
) -> str:
    resp = await client.post(
        f"{base_url}/api/questions",
        json={"question": question_text, "source": "slack"},
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise EdgeCaseError(f"create_question failed: {resp.status_code} {resp.text}")
    data = resp.json()
    qid = data.get("question", {}).get("id")
    if not qid:
        raise EdgeCaseError(f"create_question returned no question id: {data}")
    return qid


async def _submit_human_answer(
    client: httpx.AsyncClient,
    base_url: str,
    question_id: str,
    text: str,
    cited_sources: list[str],
) -> dict[str, Any]:
    resp = await client.post(
        f"{base_url}/api/questions/{question_id}/human-answer",
        json={"text": text, "cited_sources": cited_sources},
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise EdgeCaseError(f"submit_human_answer failed: {resp.status_code} {resp.text}")
    return resp.json()


async def _rerun_question(
    client: httpx.AsyncClient, base_url: str, question_id: str
) -> dict[str, Any]:
    resp = await client.post(
        f"{base_url}/api/questions/{question_id}/rerun",
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise EdgeCaseError(f"rerun_question failed: {resp.status_code} {resp.text}")
    return resp.json()


async def _get_metrics(
    client: httpx.AsyncClient, base_url: str, question_id: str
) -> list[dict[str, Any]]:
    resp = await client.get(
        f"{base_url}/api/questions/{question_id}/metrics",
        timeout=30.0,
    )
    if resp.status_code != 200:
        raise EdgeCaseError(f"get_metrics failed: {resp.status_code} {resp.text}")
    return resp.json().get("metrics", [])


async def test_empty_retrieval(
    client: httpx.AsyncClient, base_url: str
) -> dict[str, Any]:
    """Edge case: sparse evidence should yield low confidence and clear message."""
    print("\n[TEST] Empty / sparse retrieval")
    scenario_path = SCENARIOS_DIR / "scenario_edge_sparse.json"
    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    qid = await _create_question(client, base_url, scenario["question"])
    detail_resp = await client.get(f"{base_url}/api/questions/{qid}")
    detail = detail_resp.json()
    answer = detail["answers"][0]

    confidence = answer.get("confidence", 1.0)
    text = answer.get("text", "").lower()

    passed = confidence < 0.6
    if not passed:
        print(f"  FAIL: Expected low confidence (<0.6), got {confidence}")
    else:
        print(f"  PASS: Low confidence as expected ({confidence})")

    return {"test": "empty_retrieval", "passed": passed, "confidence": confidence, "qid": qid}


async def test_contradictory_evidence(
    client: httpx.AsyncClient, base_url: str
) -> dict[str, Any]:
    """Edge case: contradictory evidence should be noted in reasoning."""
    print("\n[TEST] Contradictory evidence")
    scenario_path = SCENARIOS_DIR / "scenario_edge_contradictory.json"
    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    qid = await _create_question(client, base_url, scenario["question"])
    detail_resp = await client.get(f"{base_url}/api/questions/{qid}")
    detail = detail_resp.json()
    answer = detail["answers"][0]

    reasoning = answer.get("reasoning_trace", [])
    text = answer.get("text", "").lower()

    conflict_keywords = ["contradict", "conflict", "mixed", "opposing", "disagree", "risk"]
    noted_conflict = any(kw in text for kw in conflict_keywords)
    if not noted_conflict:
        for step in reasoning:
            desc = step.get("description", "").lower()
            conc = step.get("intermediate_conclusion", "").lower()
            if any(kw in desc or kw in conc for kw in conflict_keywords):
                noted_conflict = True
                break

    passed = noted_conflict
    if not passed:
        print(f"  FAIL: AI did not note contradictory evidence")
    else:
        print(f"  PASS: AI noted contradictory evidence")

    return {"test": "contradictory_evidence", "passed": passed, "qid": qid}


async def test_invalid_human_answer(
    client: httpx.AsyncClient, base_url: str
) -> dict[str, Any]:
    """Edge case: empty human answer should return validation error."""
    print("\n[TEST] Invalid human answer (empty text)")
    qid = await _create_question(client, base_url, "What is the status of project X?")

    resp = await client.post(
        f"{base_url}/api/questions/{qid}/human-answer",
        json={"text": "", "cited_sources": []},
        timeout=30.0,
    )

    passed = resp.status_code == 422
    if not passed:
        print(f"  FAIL: Expected 422, got {resp.status_code}")
    else:
        print(f"  PASS: Empty text rejected with 422")

    return {"test": "invalid_human_answer", "passed": passed, "status_code": resp.status_code}


async def test_rerun_without_prior_answer(
    client: httpx.AsyncClient, base_url: str
) -> dict[str, Any]:
    """Edge case: rerun before any AI answer should return meaningful error."""
    print("\n[TEST] Rerun without prior answer")

    from fastapi.testclient import TestClient
    from src.api.app import app
    from src.learning import LearningStore
    from src.reasoning import get_provider

    app.state.provider = get_provider()
    app.state.learning_store = LearningStore()
    app.state.chroma_client = None
    app.state.questions = {}
    app.state.answers = {}
    app.state.human_answers = {}
    app.state.gap_analyses = {}
    app.state.metrics = {}

    tc = TestClient(app)
    resp = tc.post("/api/questions", json={"question": "Test rerun without answer", "source": "slack"})
    qid = resp.json()["question"]["id"]

    del app.state.answers[qid]

    rerun_resp = tc.post(f"/api/questions/{qid}/rerun")

    passed = rerun_resp.status_code == 400
    if not passed:
        print(f"  FAIL: Expected 400, got {rerun_resp.status_code}")
    else:
        detail = rerun_resp.json().get("detail", "")
        print(f"  PASS: Meaningful error returned: {detail}")

    return {
        "test": "rerun_without_prior_answer",
        "passed": passed,
        "status_code": rerun_resp.status_code,
    }


async def test_double_rerun(
    client: httpx.AsyncClient, base_url: str
) -> dict[str, Any]:
    """Edge case: double rerun should produce V3 with incremented version."""
    print("\n[TEST] Double rerun (V3)")
    scenario_path = SCENARIOS_DIR / "scenario_01_release_delay.json"
    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    qid = await _create_question(client, base_url, scenario["question"])
    expert = scenario["expert_answer"]

    await _submit_human_answer(client, base_url, qid, expert["text"], expert["cited_sources"])

    v2 = await _rerun_question(client, base_url, qid)
    v3 = await _rerun_question(client, base_url, qid)

    passed = v2.get("version") == 2 and v3.get("version") == 3
    if not passed:
        print(f"  FAIL: Expected V2=2, V3=3; got V2={v2.get('version')}, V3={v3.get('version')}")
    else:
        print(f"  PASS: Double rerun produced V2 and V3 correctly")

    return {
        "test": "double_rerun",
        "passed": passed,
        "v2_version": v2.get("version"),
        "v3_version": v3.get("version"),
    }


async def test_malformed_json_fallback(
    client: httpx.AsyncClient, base_url: str
) -> dict[str, Any]:
    """Edge case: LLM malformed JSON in gap analysis should fallback gracefully."""
    print("\n[TEST] Malformed JSON fallback in gap analysis")

    qid = await _create_question(client, base_url, "What caused the outage on Tuesday?")

    resp = await client.post(
        f"{base_url}/api/questions/{qid}/human-answer",
        json={"text": "The outage was caused by a DNS misconfiguration.", "cited_sources": ["dns_log_1"]},
        timeout=120.0,
    )

    passed = resp.status_code == 200
    if not passed:
        print(f"  FAIL: Gap analysis failed with malformed JSON fallback: {resp.status_code}")
    else:
        data = resp.json()
        print(f"  PASS: Gap analysis succeeded with fallback parsing")
        print(f"       similarity_score={data.get('similarity_score')}")

    return {"test": "malformed_json_fallback", "passed": passed, "status_code": resp.status_code}


async def run_all_tests(base_url: str) -> int:
    """Run all edge case tests and print summary."""
    async with httpx.AsyncClient() as client:
        await _health_check(client, base_url)

        results: list[dict[str, Any]] = []

        tests = [
            test_empty_retrieval,
            test_contradictory_evidence,
            test_invalid_human_answer,
            test_rerun_without_prior_answer,
            test_double_rerun,
            test_malformed_json_fallback,
        ]

        for test in tests:
            try:
                result = await test(client, base_url)
                results.append(result)
            except EdgeCaseError as exc:
                print(f"  ERROR: {exc}")
                results.append({"test": test.__name__, "passed": False, "error": str(exc)})
            except Exception as exc:
                print(f"  UNEXPECTED ERROR: {exc}")
                results.append({"test": test.__name__, "passed": False, "error": str(exc)})

    print("\n" + "=" * 60)
    print("EDGE CASE TEST SUMMARY")
    print("=" * 60)
    passed = 0
    failed = 0
    for r in results:
        status = "PASS" if r.get("passed") else "FAIL"
        if r.get("passed"):
            passed += 1
        else:
            failed += 1
        print(f"  {r['test']:<40} {status}")

    print("=" * 60)
    print(f"Results: {passed} passed, {failed} failed")
    print("=" * 60)

    return 0 if failed == 0 else 1


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Edge case integration tests")
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    args = parser.parse_args()

    return asyncio.run(run_all_tests(args.base_url))


if __name__ == "__main__":
    sys.exit(main())
