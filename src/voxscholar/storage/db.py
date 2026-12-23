"""PostgreSQL 16 + ``pgvector`` async engine helper (optional ``postgres`` extra)."""

from __future__ import annotations

from typing import Any


def create_async_db_engine(
    database_url: str,
    *,
    pool_size: int = 10,
    max_overflow: int = 10,
) -> Any:
    """Create an async SQLAlchemy engine lazily so memory mode needs no DB driver."""
    try:
        from sqlalchemy.ext.asyncio import create_async_engine
    except ImportError as exc:
        raise RuntimeError(
            "PostgreSQL backend requires optional extras. Install with: "
            "uv pip install -e '.[postgres]'"
        ) from exc
    return create_async_engine(
        database_url,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_pre_ping=True,
    )
