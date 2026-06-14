"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

# Load .env file if it exists
_env_path = Path(".env")
if _env_path.exists():
    load_dotenv(_env_path)
else:
    load_dotenv()  # Try default locations


def _getenv(key: str, default: str | None = None, required: bool = False) -> str:
    """Get environment variable with optional default and required check."""
    value = os.environ.get(key, default or "")
    if required and not value:
        raise ValueError(f"Missing required environment variable: {key}")
    return value


OPENROUTER_API_KEY: str = _getenv("OPENROUTER_API_KEY", required=True)
OPENROUTER_BASE_URL: str = _getenv("OPENROUTER_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL: str = _getenv("LLM_MODEL", "openai/gpt-4o-mini")
EMBEDDING_MODEL: str = _getenv("EMBEDDING_MODEL", "openai/text-embedding-3-small")
PROVIDER: str = _getenv("PROVIDER", "openrouter").lower()
CHROMA_DB_PATH: Path = Path(_getenv("CHROMA_DB_PATH", "chroma_db"))
LOG_LEVEL: str = _getenv("LOG_LEVEL", "INFO")