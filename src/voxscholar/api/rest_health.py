"""Health and readiness probe endpoints."""

from __future__ import annotations

import time
from datetime import UTC, datetime

from fastapi import APIRouter, Request
from fastapi.responses import JSONResponse

from voxscholar.api.schemas import HealthLiveResponse, HealthReadyResponse
from voxscholar.observability.metrics import metrics_registry

router = APIRouter(prefix="/api/v1/health", tags=["health"])


@router.get("/live", response_model=HealthLiveResponse)
async def health_live(request: Request) -> HealthLiveResponse:
    """Liveness probe indicating the process and event loop are responsive."""
    started_at: float = getattr(request.app.state, "started_at", time.monotonic())
    uptime = max(0, int(time.monotonic() - started_at))
    return HealthLiveResponse(
        status="ok",
        uptime_seconds=uptime,
        version=request.app.version,
    )


@router.get("/ready", response_model=HealthReadyResponse)
async def health_ready(request: Request) -> HealthReadyResponse | JSONResponse:
    """Readiness probe reporting storage backend, provider modes, and metrics."""
    store = request.app.state.store
    providers = request.app.state.providers
    settings = request.app.state.settings
    store_ok = await store.health_check()
    payload = HealthReadyResponse(
        status="ready" if store_ok else "unready",
        checks={
            "storage": {"backend": settings.STORAGE_BACKEND, "ok": store_ok},
            "providers": dict(providers.names),
            "embedding_dim": settings.EMBEDDING_DIM,
            "metrics": metrics_registry.summary(),
        },
        timestamp=datetime.now(UTC),
    )
    if not store_ok:
        return JSONResponse(status_code=503, content=payload.model_dump(mode="json"))
    return payload
