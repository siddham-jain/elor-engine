from __future__ import annotations

import chromadb
from fastapi import FastAPI, HTTPException

from src import config

from src.api import errors
from src.api.middleware import ProcessTimeMiddleware
from src.api.routes import router
from src.learning import LearningStore
from src.reasoning import get_provider

app = FastAPI(title="Organizational Reasoning Engine")

app.add_middleware(ProcessTimeMiddleware)

app.add_exception_handler(HTTPException, errors.http_exception_handler)
app.add_exception_handler(errors.QuestionNotFoundError, errors.question_not_found_handler)
app.add_exception_handler(errors.EvidenceNotAvailableError, errors.evidence_not_available_handler)
app.add_exception_handler(errors.ProviderError, errors.provider_error_handler)
app.add_exception_handler(errors.ScoringError, errors.scoring_error_handler)
app.add_exception_handler(Exception, errors.uncaught_error_handler)


@app.on_event("startup")
async def startup() -> None:
    """Wire up app-level singletons at startup."""
    app.state.provider = get_provider()
    app.state.learning_store = LearningStore()
    app.state.chroma_client = chromadb.PersistentClient(
        path=str(config.CHROMA_DB_PATH)
    )
    app.state.questions = {}
    app.state.answers = {}
    app.state.human_answers = {}
    app.state.gap_analyses = {}
    app.state.metrics = {}


app.include_router(router)
