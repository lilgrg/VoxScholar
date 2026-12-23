"""FastAPI application factory, lifespan wiring, middleware, and static UI mount."""

from __future__ import annotations

import asyncio
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles

from voxscholar.agent.engine import ResearchEngine
from voxscholar.api import rest_documents, rest_health, rest_research, ws_voice
from voxscholar.api.schemas import ErrorDetail, ErrorEnvelope
from voxscholar.config import Settings, get_settings
from voxscholar.ingestion.pipeline import DocumentIngestor
from voxscholar.observability.logging import configure_logging, get_logger, set_correlation_ids
from voxscholar.observability.tracing import new_trace_id
from voxscholar.providers.factory import build_providers
from voxscholar.storage.db import create_async_db_engine
from voxscholar.storage.pg_repository import PostgresDocumentStore
from voxscholar.storage.repository import DocumentStore, InMemoryDocumentStore

_logger = get_logger("voxscholar.main")


def _build_error_response(
    *,
    code: str,
    message: str,
    status_code: int,
    request_id: str | None = None,
    trace_id: str | None = None,
    retryable: bool = False,
    details: dict[str, object] | None = None,
) -> JSONResponse:
    envelope = ErrorEnvelope(
        error=ErrorDetail(
            code=code,
            message=message,
            http_status=status_code,
            retryable=retryable,
            details=details or {},
            request_id=request_id,
            trace_id=trace_id,
            timestamp=datetime.now(UTC),
        )
    )
    return JSONResponse(status_code=status_code, content=envelope.model_dump(mode="json"))


def create_app(settings: Settings | None = None) -> FastAPI:
    """Create and configure a VoxScholar ``FastAPI`` application instance."""
    resolved = settings or get_settings()
    configure_logging(resolved.LOG_LEVEL)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.started_at = time.monotonic()
        app.state.settings = resolved
        app.state.background_tasks = set()

        providers = build_providers(resolved)
        app.state.providers = providers

        db_engine = None
        if resolved.STORAGE_BACKEND == "postgres":
            db_engine = create_async_db_engine(
                resolved.DATABASE_URL,
                pool_size=resolved.DB_POOL_SIZE,
                max_overflow=resolved.DB_MAX_OVERFLOW,
            )
            store: DocumentStore = PostgresDocumentStore(db_engine)
        else:
            store = InMemoryDocumentStore()

        app.state.store = store
        app.state.ingestor = DocumentIngestor(
            store=store,
            embedding_provider=providers.embedding,
            max_upload_size_bytes=resolved.max_upload_size_bytes,
        )
        app.state.engine = ResearchEngine(
            store=store,
            llm=providers.llm,
            embedding=providers.embedding,
            search=providers.search,
            external_search_timeout_s=resolved.EXTERNAL_SEARCH_TIMEOUT_S,
            external_search_max_results=resolved.EXTERNAL_SEARCH_MAX_RESULTS,
            default_max_critic_loops=resolved.MAX_CRITIC_LOOPS,
        )

        _logger.info(
            "voxscholar_started",
            env=resolved.APP_ENV,
            storage=resolved.STORAGE_BACKEND,
            providers=providers.names,
            embedding_dim=resolved.EMBEDDING_DIM,
        )
        try:
            yield
        finally:
            pending: set[asyncio.Task[object]] = app.state.background_tasks
            for task in list(pending):
                task.cancel()
            if db_engine is not None:
                await db_engine.dispose()
            _logger.info("voxscholar_stopped")

    app = FastAPI(
        title="VoxScholar API",
        version="0.1.0",
        description="Voice-first, research-grade AI document assistant (doc-pilot-research)",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved.allowed_origins_list or ["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.middleware("http")
    async def correlation_middleware(request: Request, call_next):  # type: ignore[no-untyped-def]
        request_id = request.headers.get("X-Request-ID") or f"req_{uuid.uuid4().hex[:16]}"
        trace_id = request.headers.get("X-Trace-ID") or new_trace_id()
        set_correlation_ids(request_id=request_id, trace_id=trace_id)
        response = await call_next(request)
        response.headers["X-Request-ID"] = request_id
        response.headers["X-Trace-ID"] = trace_id
        return response

    @app.exception_handler(HTTPException)
    async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
        return _build_error_response(
            code=f"HTTP_{exc.status_code}",
            message=str(exc.detail),
            status_code=exc.status_code,
            request_id=request.headers.get("X-Request-ID"),
            trace_id=request.headers.get("X-Trace-ID"),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
        return _build_error_response(
            code="VALIDATION_ERROR",
            message="Request payload failed schema validation.",
            status_code=422,
            request_id=request.headers.get("X-Request-ID"),
            trace_id=request.headers.get("X-Trace-ID"),
            details={"errors": exc.errors()},
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
        _logger.error("unhandled_exception", error=str(exc), path=request.url.path)
        return _build_error_response(
            code="INTERNAL_SERVER_ERROR",
            message="An unexpected internal error occurred.",
            status_code=500,
            request_id=request.headers.get("X-Request-ID"),
            trace_id=request.headers.get("X-Trace-ID"),
            retryable=True,
        )

    app.include_router(rest_health.router)
    app.include_router(rest_documents.router)
    app.include_router(rest_research.router)
    app.include_router(ws_voice.router)

    # Mount minimal zero-build frontend at /ui (and / when index.html exists).
    frontend_dir = Path(__file__).resolve().parents[2] / "frontend"
    if frontend_dir.is_dir():
        app.mount("/ui", StaticFiles(directory=str(frontend_dir), html=True), name="frontend-ui")
        app.mount("/", StaticFiles(directory=str(frontend_dir), html=True), name="frontend-root")

    return app


app = create_app()
