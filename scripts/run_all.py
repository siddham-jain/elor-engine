#!/usr/bin/env python3
"""Single command to run the complete pipeline: verify, ingest, server, score."""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

import httpx

PROJECT_ROOT = Path(__file__).parent.parent
DEFAULT_BASE_URL = "http://localhost:8000"


def run_verify() -> int:
    """Run scenario validation."""
    print("\n" + "=" * 60)
    print("STEP 1: Verify scenario files")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.verify_scenarios", "--path", "data/scenarios"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        print("VERIFY FAILED — aborting pipeline.")
        return 1
    print("VERIFY PASSED")
    return 0


def run_ingest() -> int:
    """Run ChromaDB ingestion."""
    print("\n" + "=" * 60)
    print("STEP 2: Ingest scenarios into ChromaDB")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.ingest", "--verify"],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.returncode != 0:
        print(result.stderr)
        print("INGEST FAILED — aborting pipeline.")
        return 1
    print("INGEST PASSED")
    return 0


def start_server() -> subprocess.Popen:
    """Start the uvicorn server in a subprocess."""
    print("\n" + "=" * 60)
    print("STEP 3: Start API server")
    print("=" * 60)
    proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "src.api.app:app", "--host", "0.0.0.0", "--port", "8000"],
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )

    # Wait for server to be ready
    max_wait = 30
    for i in range(max_wait):
        try:
            resp = httpx.get(f"{DEFAULT_BASE_URL}/health", timeout=2.0)
            if resp.status_code == 200:
                print("Server is ready.")
                return proc
        except Exception:
            pass
        time.sleep(1)
        print(f"  Waiting for server... ({i + 1}/{max_wait})")

    print("SERVER FAILED TO START — aborting pipeline.")
    proc.terminate()
    proc.wait(timeout=5)
    raise RuntimeError("Server did not start in time")


def run_score(base_url: str) -> int:
    """Run the end-to-end scoring evaluation."""
    print("\n" + "=" * 60)
    print("STEP 4: Run end-to-end scoring")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.score", "--all", "--verbose", "--base-url", base_url],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode


def run_edge_cases(base_url: str) -> int:
    """Run edge case tests."""
    print("\n" + "=" * 60)
    print("STEP 5: Run edge case tests")
    print("=" * 60)
    result = subprocess.run(
        [sys.executable, "-m", "scripts.test_edge_cases", "--base-url", base_url],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
    )
    print(result.stdout)
    if result.stderr:
        print(result.stderr)
    return result.returncode


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run the complete pipeline: verify, ingest, server, score, edge cases"
    )
    parser.add_argument(
        "--skip-verify",
        action="store_true",
        help="Skip scenario validation",
    )
    parser.add_argument(
        "--skip-ingest",
        action="store_true",
        help="Skip ingestion (assumes data is already ingested)",
    )
    parser.add_argument(
        "--skip-edge-cases",
        action="store_true",
        help="Skip edge case tests",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default=DEFAULT_BASE_URL,
        help=f"API base URL (default: {DEFAULT_BASE_URL})",
    )
    args = parser.parse_args()

    server_proc = None
    try:
        if not args.skip_verify:
            if run_verify() != 0:
                return 1

        if not args.skip_ingest:
            if run_ingest() != 0:
                return 1

        server_proc = start_server()

        score_rc = run_score(args.base_url)
        edge_rc = 0
        if not args.skip_edge_cases:
            edge_rc = run_edge_cases(args.base_url)

        print("\n" + "=" * 60)
        print("PIPELINE COMPLETE")
        print("=" * 60)
        if score_rc == 0 and edge_rc == 0:
            print("OVERALL RESULT: PASS")
            return 0
        else:
            print(f"OVERALL RESULT: FAIL (score={score_rc}, edge_cases={edge_rc})")
            return 1

    except KeyboardInterrupt:
        print("\nInterrupted by user.")
        return 130
    finally:
        if server_proc is not None:
            print("\nShutting down server...")
            server_proc.send_signal(signal.SIGTERM)
            try:
                server_proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                server_proc.kill()
                server_proc.wait()


if __name__ == "__main__":
    sys.exit(main())
