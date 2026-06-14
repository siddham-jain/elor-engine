#!/usr/bin/env python3
"""CLI entrypoint for the ChromaDB ingestion pipeline."""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.ingestion import run_ingestion
from src.rag.retrieval import format_evidence_for_prompt, retrieve


def main() -> None:
    """Run the ingestion pipeline."""
    parser = argparse.ArgumentParser(description="ChromaDB Ingestion Pipeline")
    parser.add_argument(
        "--verify",
        action="store_true",
        help="Run a test retrieval after ingestion to verify the RAG engine.",
    )
    args = parser.parse_args()

    print("=" * 60)
    print("ChromaDB Ingestion Pipeline")
    print("=" * 60)
    run_ingestion(data_dir="./data/scenarios")
    print("=" * 60)
    print("Ingestion complete.")

    if args.verify:
        print("\n" + "=" * 60)
        print("Verification: Test Retrieval")
        print("=" * 60)
        _run_verification()
        print("=" * 60)


def _run_verification() -> None:
    """Run a test retrieval and print results."""
    test_question = "Why did the market-making strategy miss 847 fills?"
    print(f"Question: {test_question}")

    chunks = asyncio.run(retrieve(test_question, top_k=10))
    print(f"Retrieved {len(chunks)} chunks.")

    if not chunks:
        print("ERROR: No chunks retrieved.")
        sys.exit(1)

    source_types = {chunk.source_type for chunk in chunks}
    print(f"Source types found: {source_types}")

    if len(chunks) < 3:
        print(f"ERROR: Expected >=3 chunks, got {len(chunks)}.")
        sys.exit(1)

    if len(source_types) < 2:
        print(f"ERROR: Expected >=2 different source types, got {len(source_types)}.")
        sys.exit(1)

    print("\nFormatted evidence:")
    print(format_evidence_for_prompt(chunks))
    print("\nVerification PASSED.")


if __name__ == "__main__":
    main()