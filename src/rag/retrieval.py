"""RAG retrieval engine for ChromaDB-based evidence retrieval."""

from __future__ import annotations

import uuid

import chromadb

from src import config
from src.models import EvidenceChunk
from src.reasoning import get_provider


async def retrieve(
    question: str,
    collection_name: str = "org_knowledge",
    top_k: int = 10,
) -> list[EvidenceChunk]:
    """Embed a question and retrieve top-k similar documents from ChromaDB.

    Args:
        question: The question text to embed and query.
        collection_name: Name of the ChromaDB collection to query.
        top_k: Number of top similar documents to retrieve.

    Returns:
        List of EvidenceChunk models ordered by relevance.
    """
    provider = get_provider()

    # Embed the question
    embeddings = await provider.embed([question])
    query_embedding = embeddings[0]

    # Initialize ChromaDB client and collection
    client = chromadb.PersistentClient(path=str(config.CHROMA_DB_PATH))
    collection = client.get_or_create_collection(name=collection_name)

    # Query ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    # Build EvidenceChunk models from results
    chunks: list[EvidenceChunk] = []

    # ChromaDB returns lists of lists; unwrap the outer list for single query
    documents = results.get("documents", [[]])[0] or []
    metadatas = results.get("metadatas", [[]])[0] or []
    ids = results.get("ids", [[]])[0] or []

    for doc, meta, doc_id in zip(documents, metadatas, ids):
        if not doc:
            continue

        chunks.append(
            EvidenceChunk(
                id=doc_id or str(uuid.uuid4()),
                text=doc,
                source_type=meta.get("source_type", "unknown"),
                source_id=meta.get("source_id", ""),
                metadata=dict(meta) if meta else {},
            )
        )

    return chunks


def format_evidence_for_prompt(chunks: list[EvidenceChunk]) -> str:
    """Format a list of EvidenceChunk models into a single prompt string.

    Args:
        chunks: List of EvidenceChunk models.

    Returns:
        Formatted string with each chunk prefixed by source info.
    """
    lines: list[str] = []
    for chunk in chunks:
        lines.append(f"[Source: {chunk.source_type}/{chunk.source_id}] {chunk.text}")
    return "\n\n".join(lines)
