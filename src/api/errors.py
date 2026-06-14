"""Custom exceptions and FastAPI exception handlers."""

from __future__ import annotations

from fastapi import HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse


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


def _is_htmx(request: Request) -> bool:
    """Check if the request comes from HTMX."""
    return request.headers.get("HX-Request") == "true"


def _error_html(title: str, message: str, detail: str | None = None) -> str:
    """Render an error message as an HTML fragment for HTMX swaps."""
    detail_html = f"<p>{detail}</p>" if detail else ""
    return (
        f'<div class="error-msg">'
        f"<h4>{title}</h4>"
        f"<p>{message}</p>"
        f"{detail_html}"
        f"</div>"
    )


async def question_not_found_handler(
    request: Request, exc: QuestionNotFoundError
) -> HTMLResponse | JSONResponse:
    if _is_htmx(request):
        return HTMLResponse(
            status_code=404,
            content=_error_html(
                "Not Found",
                f"Question '{exc.question_id}' not found.",
            ),
        )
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
) -> HTMLResponse | JSONResponse:
    if _is_htmx(request):
        return HTMLResponse(
            status_code=422,
            content=_error_html(
                "No Evidence",
                f"No evidence could be retrieved for: {exc.question}",
            ),
        )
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
) -> HTMLResponse | JSONResponse:
    if _is_htmx(request):
        return HTMLResponse(
            status_code=503,
            content=_error_html(
                "Provider Unavailable",
                "LLM provider is currently unavailable.",
                detail=exc.message,
            ),
        )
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
) -> HTMLResponse | JSONResponse:
    if _is_htmx(request):
        return HTMLResponse(
            status_code=422,
            content=_error_html(
                "Scoring Failed",
                "Gap analysis scoring failed.",
                detail=exc.message,
            ),
        )
    return JSONResponse(
        status_code=422,
        content={
            "error": "ScoringError",
            "message": "Gap analysis scoring failed.",
            "detail": exc.message,
        },
    )


async def http_exception_handler(
    request: Request, exc: HTTPException
) -> HTMLResponse | JSONResponse:
    """Handle FastAPI HTTPException with HTML for HTMX requests."""
    if _is_htmx(request):
        return HTMLResponse(
            status_code=exc.status_code,
            content=_error_html(
                f"Error {exc.status_code}",
                str(exc.detail) if exc.detail else "An error occurred.",
            ),
        )
    return JSONResponse(
        status_code=exc.status_code,
        content={"error": f"HTTP{exc.status_code}", "message": str(exc.detail) if exc.detail else None},
    )


async def uncaught_error_handler(
    request: Request, exc: Exception
) -> HTMLResponse | JSONResponse:
    if _is_htmx(request):
        return HTMLResponse(
            status_code=500,
            content=_error_html(
                "Error",
                "An unexpected error occurred.",
            ),
        )
    return JSONResponse(
        status_code=500,
        content={
            "error": "InternalServerError",
            "message": "An unexpected error occurred.",
            "detail": str(exc) if hasattr(exc, "message") else None,
        },
    )