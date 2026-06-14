"""Custom exceptions and FastAPI exception handlers."""

from __future__ import annotations

from fastapi import Request
from fastapi.responses import JSONResponse


class QuestionNotFoundError(Exception):
    """Raised when a question ID does not exist in the store."""

    def __init__(self, question_id: str) -> None:
        self.question_id = question_id
        super().__init__(f"Question not found: {question_id}")


class EvidenceNotAvailableError(Exception):
    """Raised when evidence retrieval returns no useful results."""

    def __init__(self, question: str) -> None:
        self.question = question
        super().__init__(f"No evidence available for question: {question}")


class ProviderError(Exception):
    """Raised when the LLM provider fails (API error, timeout, etc.)."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


class ScoringError(Exception):
    """Raised when gap analysis scoring fails."""

    def __init__(self, message: str) -> None:
        self.message = message
        super().__init__(message)


async def question_not_found_handler(
    request: Request, exc: QuestionNotFoundError
) -> JSONResponse:
    return JSONResponse(
        status_code=404,
        content={
            "error": "QuestionNotFoundError",
            "message": f"Question '{exc.question_id}' not found.",
            "detail": None,
        },
    )


async def evidence_not_available_handler(
    request: Request, exc: EvidenceNotAvailableError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "EvidenceNotAvailableError",
            "message": f"No evidence could be retrieved for: {exc.question}",
            "detail": None,
        },
    )


async def provider_error_handler(
    request: Request, exc: ProviderError
) -> JSONResponse:
    return JSONResponse(
        status_code=503,
        content={
            "error": "ProviderError",
            "message": "LLM provider is currently unavailable.",
            "detail": exc.message,
        },
    )


async def scoring_error_handler(
    request: Request, exc: ScoringError
) -> JSONResponse:
    return JSONResponse(
        status_code=422,
        content={
            "error": "ScoringError",
            "message": "Gap analysis scoring failed.",
            "detail": exc.message,
        },
    )


async def uncaught_error_handler(
    request: Request, exc: Exception
) -> JSONResponse:
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred.",
            "detail": str(exc) if hasattr(exc, "message") else None,
        },
    )