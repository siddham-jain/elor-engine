"""ChromaDB ingestion pipeline for organizational knowledge."""

from __future__ import annotations

import json
import os
from pathlib import Path

import chromadb


def load_scenarios(data_dir: str) -> list[dict]:
    """Load all scenario JSON files from a directory.

    Args:
        data_dir: Path to directory containing scenario JSON files.

    Returns:
        List of scenario dictionaries.
    """
    scenarios = []
    path = Path(data_dir)
    for file_path in sorted(path.glob("scenario_*.json")):
        with open(file_path) as f:
            scenarios.append(json.load(f))
    return scenarios


def _extract_source_documents(
    scenario: dict, source_key: str, source_type: str
) -> list[dict]:
    """Extract and chunk documents from a single source type.

    Args:
        scenario: The scenario dictionary.
        source_key: Key in scenario containing source items (e.g., "slack_threads").
        source_type: Type label for the source (e.g., "slack").

    Returns:
        List of document dicts with text and metadata.
    """
    documents = []
    scenario_id = scenario.get("scenario_id", "unknown")

    for item in scenario.get(source_key, []):
        source_id = item.get("source_id", "")
        timestamp = item.get("timestamp", "")

        # Build text content based on source type
        if source_type == "slack":
            content = item.get("content", "")
            text = f"[{source_type}/{source_id}] {item.get('author', '')}: {content}"
        elif source_type == "jira":
            text = f"[{source_type}/{source_id}] {item.get('summary', '')}"
            comments = item.get("comments", [])
            if comments:
                comment_texts = [c.get("text", "") for c in comments]
                text += "\n\nComments:\n" + "\n".join(f"- {c}" for c in comment_texts)
        elif source_type == "wiki":
            text = f"[{source_type}/{source_id}] {item.get('title', '')}\n{item.get('content', '')}"
        elif source_type == "git":
            text = f"[{source_type}/{source_id}] {item.get('message', '')}"
        else:
            text = f"[{source_type}/{source_id}] {str(item)}"

        # Chunk by paragraph (split on \n\n)
        chunks = [c.strip() for c in text.split("\n\n") if c.strip()]
        for chunk_idx, chunk_text in enumerate(chunks):
            documents.append({
                "text": chunk_text,
                "metadata": {
                    "source_type": source_type,
                    "source_id": source_id,
                    "scenario_id": scenario_id,
                    "timestamp": timestamp,
                    "chunk_idx": chunk_idx,
                },
            })

    return documents


def extract_documents(scenario: dict) -> list[dict]:
    """Extract documents from a scenario, chunked by paragraph.

    Args:
        scenario: A scenario dictionary loaded from JSON.

    Returns:
        List of documents with "text" and "metadata" keys.
    """
    documents: list[dict] = []

    # Extract from each source type
    documents.extend(_extract_source_documents(scenario, "slack_threads", "slack"))
    documents.extend(_extract_source_documents(scenario, "jira_tickets", "jira"))
    documents.extend(_extract_source_documents(scenario, "wiki_docs", "wiki"))
    documents.extend(_extract_source_documents(scenario, "git_commits", "git"))

    return documents


def ingest_documents(
    documents: list[dict],
    collection_name: str = "org_knowledge",
    db_path: str = "./chroma_db",
) -> None:
    """Ingest documents into ChromaDB with embeddings.

    This function is idempotent: if the collection already has documents,
    it will not ingest duplicates.

    Args:
        documents: List of documents with "text" and "metadata" keys.
        collection_name: Name of the ChromaDB collection.
        db_path: Path to the ChromaDB persistent storage directory.
    """
    if not documents:
        print("No documents to ingest.")
        return

    # Initialize ChromaDB client
    client = chromadb.PersistentClient(path=db_path)
    collection = client.get_or_create_collection(name=collection_name)

    # Idempotency check
    if collection.count() > 0:
        print(f"Collection '{collection_name}' already has {collection.count()} documents. Skipping ingestion.")
        return

    # Get provider for embeddings
    from src.reasoning import get_provider

    provider = get_provider()

    # Prepare data for ingestion
    texts = [doc["text"] for doc in documents]
    metadatas = [doc["metadata"] for doc in documents]
    ids = [
        f"doc_{doc['metadata']['scenario_id']}_{doc['metadata']['source_type']}_{doc['metadata']['source_id']}_{doc['metadata']['chunk_idx']}"
        for doc in documents
    ]

    # Generate embeddings
    import asyncio
    embeddings = asyncio.run(provider.embed(texts))

    # Add to collection
    collection.add(
        documents=texts,
        metadatas=metadatas,
        ids=ids,
        embeddings=embeddings,
    )

    print(f"Ingested {len(documents)} documents into collection '{collection_name}'.")


def run_ingestion(data_dir: str = "./data/scenarios") -> None:
    """Run the full ingestion pipeline.

    Args:
        data_dir: Path to directory containing scenario JSON files.
    """
    print(f"Loading scenarios from {data_dir}...")
    scenarios = load_scenarios(data_dir)
    print(f"Loaded {len(scenarios)} scenarios.")

    all_documents: list[dict] = []
    for scenario in scenarios:
        docs = extract_documents(scenario)
        all_documents.extend(docs)
        print(f"  {scenario.get('scenario_id', 'unknown')}: {len(docs)} document chunks")

    print(f"Total document chunks: {len(all_documents)}")
    ingest_documents(all_documents)