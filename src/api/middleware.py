"""FastAPI middleware for request timing and error boundary."""

from __future__ import annotations

import time

from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware


class ProcessTimeMiddleware(BaseHTTPMiddleware):
    """Adds X-Process-Time header with request processing duration in seconds."""

    async def dispatch(self, request: Request, call_next: Request) -> Response:
        start = time.perf_counter()
        response = await call_next(request)
        process_time = time.perf_counter() - start
        response.headers["X-Process-Time"] = str(round(process_time, 6))
        return response


async def error_boundary(request: Request, call_next: Request) -> Response:
    """Catch-all error boundary that ensures all exceptions return a JSON response."""
    try:
        return await call_next(request)
    except Exception as exc:
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": "An unexpected error occurred.",
                "detail": str(exc),
            },
        )


from fastapi.responses import JSONResponse