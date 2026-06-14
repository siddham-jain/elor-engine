"""RAG package for ChromaDB-based retrieval."""

from __future__ import annotations

from src.rag.ingestion import ingest_documents, load_scenarios, run_ingestion
from src.rag.retrieval import format_evidence_for_prompt, retrieve

__all__ = [
    "ingest_documents",
    "load_scenarios",
    "run_ingestion",
    "retrieve",
    "format_evidence_for_prompt",
]