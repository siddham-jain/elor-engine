#!/usr/bin/env python3
"""CLI entrypoint for the ChromaDB ingestion pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

# Ensure src is on the path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.rag.ingestion import run_ingestion


def main() -> None:
    """Run the ingestion pipeline."""
    print("=" * 60)
    print("ChromaDB Ingestion Pipeline")
    print("=" * 60)
    run_ingestion(data_dir="./data/scenarios")
    print("=" * 60)
    print("Ingestion complete.")


if __name__ == "__main__":
    main()