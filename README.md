# elor — Organizational Reasoning Engine

Reasoning engine with RAG and gap analysis. It answers organizational questions using multi-step LLM reasoning grounded in evidence from Slack threads, Jira tickets, Wiki docs, and Git commits. Gap analysis scores answers against expert ground truth and feeds learnings back into V2 reasoning.

---

## Architecture

```
Question
    │
    ▼
┌─────────┐
│   RAG   │ ←─── ChromaDB (evidence from Slack, Jira, Wiki, Git)
└────┬────┘
     │ evidence
     ▼
┌──────────────┐
│  Reasoning   │ ──→ Answer + Confidence + Reasoning Trace
│    Engine    │
└──────┬───────┘
       │
       ▼
┌──────────────┐
│ Gap Analysis │ ←─── Human Expert Answer
│ (LLM-as-     │
│   Judge)     │ ──→ Similarity, Root Cause Match, Evidence Coverage
└──────┬───────┘
       │
       ▼
┌──────────────┐
│  Learning    │ ──→ Missed Patterns + Missing Evidence
│    Store     │
└──────┬───────┘
       │
       ▼ (V2)
   Question → Reasoning Engine (with augmented context)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install -e .

# 2. Configure environment
cp .env.example .env
# Edit .env and set OPENROUTER_API_KEY if using PROVIDER=openrouter

# 3. Ingest organizational knowledge into ChromaDB
python scripts/ingest.py

# 4. Start the API server
uvicorn src.api.app:app --reload
```

Open [http://localhost:8000/docs](http://localhost:8000/docs) for the FastAPI docs.

## Docker Quick Start

```bash
docker compose up --build
```

The API will be available at [http://localhost:8000/docs](http://localhost:8000/docs).

## Demo

```bash
python scripts/ingest.py --verify
```

Run a test retrieval to verify the RAG pipeline is working correctly.

---

## Tech Stack

| Layer | Technology |
|-------|------------|
| API | FastAPI + Uvicorn |
| Reasoning | OpenRouter (OpenAI-compatible) / Mock |
| Retrieval | ChromaDB |
| Embeddings | OpenAI text-embedding-3-small |
| Config | python-dotenv |
| Data | JSON scenario files |

---

## API Endpoints

| Method | Path | Description |
|--------|------|-------------|
| `POST` | `/questions` | Submit a question for reasoning |
| `GET` | `/questions/{id}` | Retrieve a question |
| `GET` | `/questions/{id}/answer` | Get the AI answer for a question |
| `POST` | `/questions/{id}/gap-analysis` | Submit human answer and trigger gap analysis |
| `GET` | `/questions/{id}/metrics` | Get scoring metrics for a question |
| `GET` | `/health` | Health check |

---

## Success Metrics

The gap analysis engine produces three scores (0–100) per question:

- **Similarity Score** — How closely the AI answer matches the expert answer
- **Root Cause Match** — Whether the AI identified the correct root cause
- **Evidence Coverage** — How well the AI cited relevant evidence sources

These metrics are tracked per-question and drive the learning loop that augments V2 reasoning.

---

## What's Next

- [ ] Add a web UI for interactive questioning
- [ ] Persist learning events across restarts
- [ ] Support additional evidence sources (email, docs, Linear)
- [ ] Multi-turn conversation support
- [ ] Streaming responses for long reasoning traces
- [ ] `scripts/demo.py` — interactive CLI demo walkthrough