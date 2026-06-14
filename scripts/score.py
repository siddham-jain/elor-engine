#!/usr/bin/env python3
"""End-to-end evaluation script computing all 4 metrics with V1→V2 comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import httpx

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

DEFAULT_BASE_URL = "http://localhost:8000"
SCENARIOS_DIR = Path(__file__).parent.parent / "data" / "scenarios"

SUCCESS_CRITERIA = {
    "similarity_score": 75.0,
    "root_cause_match": 70.0,
    "evidence_coverage": 80.0,
    "improvement": 20.0,
}


class EvalError(Exception):
    """Raised when an evaluation step fails."""


async def _health_check(client: httpx.AsyncClient, base_url: str) -> None:
    """Verify the API is reachable."""
    try:
        resp = await client.get(f"{base_url}/health", timeout=10.0)
        resp.raise_for_status()
    except Exception as exc:
        raise EvalError(f"API health check failed: {exc}") from exc


async def _create_question(
    client: httpx.AsyncClient,
    base_url: str,
    question_text: str,
    source: str = "slack",
) -> str:
    """POST /api/questions and return the question ID."""
    resp = await client.post(
        f"{base_url}/api/questions",
        json={"question": question_text, "source": source},
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise EvalError(f"create_question failed: {resp.status_code} {resp.text}")
    data = resp.json()
    qid = data.get("question", {}).get("id")
    if not qid:
        raise EvalError(f"create_question returned no question id: {data}")
    return qid


async def _submit_human_answer(
    client: httpx.AsyncClient,
    base_url: str,
    question_id: str,
    text: str,
    cited_sources: list[str],
) -> dict[str, Any]:
    """POST /api/questions/{id}/human-answer and return the gap analysis."""
    resp = await client.post(
        f"{base_url}/api/questions/{question_id}/human-answer",
        json={"text": text, "cited_sources": cited_sources},
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise EvalError(f"submit_human_answer failed: {resp.status_code} {resp.text}")
    return resp.json()


async def _rerun_question(
    client: httpx.AsyncClient,
    base_url: str,
    question_id: str,
) -> dict[str, Any]:
    """POST /api/questions/{id}/rerun and return the V2 answer."""
    resp = await client.post(
        f"{base_url}/api/questions/{question_id}/rerun",
        timeout=120.0,
    )
    if resp.status_code != 200:
        raise EvalError(f"rerun_question failed: {resp.status_code} {resp.text}")
    return resp.json()


async def _get_metrics(
    client: httpx.AsyncClient,
    base_url: str,
    question_id: str,
) -> list[dict[str, Any]]:
    """GET /api/questions/{id}/metrics and return the metrics list."""
    resp = await client.get(
        f"{base_url}/api/questions/{question_id}/metrics",
        timeout=30.0,
    )
    if resp.status_code != 200:
        raise EvalError(f"get_metrics failed: {resp.status_code} {resp.text}")
    data = resp.json()
    return data.get("metrics", [])


def _extract_metrics(gap_analysis: dict[str, Any]) -> dict[str, float]:
    """Extract the three numeric metrics from a gap analysis response."""
    return {
        "similarity_score": float(gap_analysis.get("similarity_score", 0.0)),
        "root_cause_match": float(gap_analysis.get("root_cause_match", 0.0)),
        "evidence_coverage": float(gap_analysis.get("evidence_coverage", 0.0)),
    }


def _compute_improvement(v1: dict[str, float], v2: dict[str, float]) -> dict[str, float]:
    """Compute V2 - V1 deltas for each metric."""
    return {
        key: round(v2[key] - v1[key], 2)
        for key in ("similarity_score", "root_cause_match", "evidence_coverage")
    }


def _evaluate_criteria(v2: dict[str, float], improvement: dict[str, float]) -> dict[str, bool]:
    """Check each metric against success criteria."""
    return {
        "similarity_score": v2["similarity_score"] >= SUCCESS_CRITERIA["similarity_score"],
        "root_cause_match": v2["root_cause_match"] >= SUCCESS_CRITERIA["root_cause_match"],
        "evidence_coverage": v2["evidence_coverage"] >= SUCCESS_CRITERIA["evidence_coverage"],
        "improvement": all(
            improvement[k] >= SUCCESS_CRITERIA["improvement"]
            for k in ("similarity_score", "root_cause_match", "evidence_coverage")
        ),
    }


def _avg(values: list[float]) -> float:
    """Simple average."""
    return round(sum(values) / len(values), 2) if values else 0.0


async def evaluate_scenario(
    client: httpx.AsyncClient,
    base_url: str,
    scenario_path: Path,
    verbose: bool,
) -> dict[str, Any]:
    """Run the full V1→V2 evaluation pipeline for a single scenario."""
    with open(scenario_path, "r", encoding="utf-8") as f:
        scenario = json.load(f)

    name = scenario["scenario_id"]
    question_text = scenario["question"]
    expert = scenario["expert_answer"]
    expert_text = expert["text"]
    cited_sources = expert["cited_sources"]

    if verbose:
        print(f"\n[{name}] Starting evaluation...")
        print(f"  Question: {question_text[:80]}...")

    # Step 1: Create question → V1 answer
    qid = await _create_question(client, base_url, question_text)
    if verbose:
        print(f"  Created question: {qid}")

    # Step 2: Submit human answer → V1 gap analysis
    v1_gap = await _submit_human_answer(client, base_url, qid, expert_text, cited_sources)
    v1_metrics = _extract_metrics(v1_gap)
    if verbose:
        print(f"  V1 metrics: {v1_metrics}")

    # Step 3: Rerun → V2 answer
    v2_answer = await _rerun_question(client, base_url, qid)
    if verbose:
        print(f"  Rerun complete (answer id: {v2_answer.get('id')})")

    # Step 4: Submit human answer again → V2 gap analysis
    v2_gap = await _submit_human_answer(client, base_url, qid, expert_text, cited_sources)
    v2_metrics = _extract_metrics(v2_gap)
    if verbose:
        print(f"  V2 metrics: {v2_metrics}")

    improvement = _compute_improvement(v1_metrics, v2_metrics)
    criteria = _evaluate_criteria(v2_metrics, improvement)
    passed = all(criteria.values())

    return {
        "name": name,
        "v1": v1_metrics,
        "v2": v2_metrics,
        "improvement": improvement,
        "criteria": criteria,
        "pass": passed,
    }


async def run_evaluation(
    scenario_paths: list[Path],
    base_url: str,
    output_path: Path | None,
    verbose: bool,
) -> int:
    """Run evaluation across all requested scenarios and produce the report."""
    async with httpx.AsyncClient() as client:
        await _health_check(client, base_url)

        results: list[dict[str, Any]] = []
        errors: list[str] = []

        for path in scenario_paths:
            try:
                result = await evaluate_scenario(client, base_url, path, verbose)
                results.append(result)
            except EvalError as exc:
                errors.append(f"{path.name}: {exc}")
                print(f"ERROR evaluating {path.name}: {exc}")
            except Exception as exc:
                errors.append(f"{path.name}: {exc}")
                print(f"UNEXPECTED ERROR evaluating {path.name}: {exc}")

    if not results:
        print("\nNo scenarios evaluated successfully.")
        return 1

    # Aggregate averages
    v1_similarity = [r["v1"]["similarity_score"] for r in results]
    v1_root = [r["v1"]["root_cause_match"] for r in results]
    v1_evidence = [r["v1"]["evidence_coverage"] for r in results]

    v2_similarity = [r["v2"]["similarity_score"] for r in results]
    v2_root = [r["v2"]["root_cause_match"] for r in results]
    v2_evidence = [r["v2"]["evidence_coverage"] for r in results]

    imp_similarity = [r["improvement"]["similarity_score"] for r in results]
    imp_root = [r["improvement"]["root_cause_match"] for r in results]
    imp_evidence = [r["improvement"]["evidence_coverage"] for r in results]

    aggregate = {
        "v1_avg": {
            "similarity_score": _avg(v1_similarity),
            "root_cause_match": _avg(v1_root),
            "evidence_coverage": _avg(v1_evidence),
        },
        "v2_avg": {
            "similarity_score": _avg(v2_similarity),
            "root_cause_match": _avg(v2_root),
            "evidence_coverage": _avg(v2_evidence),
        },
        "improvement_avg": {
            "similarity_score": _avg(imp_similarity),
            "root_cause_match": _avg(imp_root),
            "evidence_coverage": _avg(imp_evidence),
        },
    }

    # Overall criteria check on aggregates
    overall_criteria = {
        "similarity_score": aggregate["v2_avg"]["similarity_score"] >= SUCCESS_CRITERIA["similarity_score"],
        "root_cause_match": aggregate["v2_avg"]["root_cause_match"] >= SUCCESS_CRITERIA["root_cause_match"],
        "evidence_coverage": aggregate["v2_avg"]["evidence_coverage"] >= SUCCESS_CRITERIA["evidence_coverage"],
        "improvement": all(
            aggregate["improvement_avg"][k] >= SUCCESS_CRITERIA["improvement"]
            for k in ("similarity_score", "root_cause_match", "evidence_coverage")
        ),
    }
    overall_pass = all(overall_criteria.values())

    report = {
        "scenarios": results,
        "aggregate": {
            **aggregate,
            "criteria": overall_criteria,
            "pass": overall_pass,
        },
        "errors": errors,
    }

    # Write report
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        print(f"\nReport written to: {output_path}")

    # Console summary
    print("\n" + "=" * 60)
    print("EVALUATION SUMMARY")
    print("=" * 60)
    print(f"{'Scenario':<30} {'V1 Sim':>8} {'V1 RC':>8} {'V1 Ev':>8} {'V2 Sim':>8} {'V2 RC':>8} {'V2 Ev':>8} {'Pass':>5}")
    print("-" * 85)
    for r in results:
        status = "PASS" if r["pass"] else "FAIL"
        print(
            f"{r['name']:<30} "
            f"{r['v1']['similarity_score']:>8.1f} "
            f"{r['v1']['root_cause_match']:>8.1f} "
            f"{r['v1']['evidence_coverage']:>8.1f} "
            f"{r['v2']['similarity_score']:>8.1f} "
            f"{r['v2']['root_cause_match']:>8.1f} "
            f"{r['v2']['evidence_coverage']:>8.1f} "
            f"{status:>5}"
        )

    print("-" * 85)
    print(
        f"{'AVERAGE':<30} "
        f"{aggregate['v1_avg']['similarity_score']:>8.1f} "
        f"{aggregate['v1_avg']['root_cause_match']:>8.1f} "
        f"{aggregate['v1_avg']['evidence_coverage']:>8.1f} "
        f"{aggregate['v2_avg']['similarity_score']:>8.1f} "
        f"{aggregate['v2_avg']['root_cause_match']:>8.1f} "
        f"{aggregate['v2_avg']['evidence_coverage']:>8.1f} "
        f"{'PASS' if overall_pass else 'FAIL':>5}"
    )

    print("\n" + "=" * 60)
    print("SUCCESS CRITERIA")
    print("=" * 60)
    for key, threshold in SUCCESS_CRITERIA.items():
        actual = aggregate["v2_avg"].get(key) or aggregate["improvement_avg"].get(key)
        if actual is None:
            continue
        met = overall_criteria.get(key, False)
        label = "PASS" if met else "FAIL"
        print(f"  {key:<20} threshold={threshold:>6.1f}  actual={actual:>6.1f}  [{label}]")

    print("\n" + "=" * 60)
    if overall_pass:
        print("OVERALL RESULT: PASS")
    else:
        print("OVERALL RESULT: FAIL")
    print("=" * 60)

    if errors:
        print(f"\nErrors encountered ({len(errors)}):")
        for err in errors:
            print(f"  - {err}")

    return 0 if overall_pass else 1


def main() -> int:
    """CLI entrypoint."""
    parser = argparse.ArgumentParser(
        description="End-to-end evaluation: V1→V2 metric comparison across scenarios"
    )
    parser.add_argument(
        "--scenario",
        type=str,
        action="append",
        help="Specific scenario file name to evaluate (e.g., scenario_01_latency_spike.json). Can be used multiple times.",
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="Evaluate all scenarios in data/scenarios/",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="report.json",
        help="Path to write the JSON report (default: report.json)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print per-step progress",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    args = parser.parse_args()

    if not args.scenario and not args.all:
        print("ERROR: Specify --scenario <file> or --all")
        return 1

    scenario_paths: list[Path] = []
    if args.all:
        if not SCENARIOS_DIR.exists():
            print(f"ERROR: Scenarios directory not found: {SCENARIOS_DIR}")
            return 1
        scenario_paths = sorted(SCENARIOS_DIR.glob("scenario_*.json"))
        if not scenario_paths:
            print(f"ERROR: No scenario files found in {SCENARIOS_DIR}")
            return 1
    else:
        for name in args.scenario:
            path = SCENARIOS_DIR / name
            if not path.exists():
                print(f"ERROR: Scenario file not found: {path}")
                return 1
            scenario_paths.append(path)

    output_path = Path(args.output) if args.output else None

    return asyncio.run(
        run_evaluation(scenario_paths, args.base_url, output_path, args.verbose)
    )


if __name__ == "__main__":
    sys.exit(main())
