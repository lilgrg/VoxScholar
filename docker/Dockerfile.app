# syntax=docker/dockerfile:1

FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

WORKDIR /build

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml REQUIREMENTS.md ./
COPY src ./src

RUN python -m venv /opt/venv \
    && /opt/venv/bin/pip install --upgrade pip \
    && /opt/venv/bin/pip install ".[postgres]"


FROM python:3.11-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH"

RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 1000 voxscholar \
    && useradd --uid 1000 --gid voxscholar --create-home --shell /bin/bash voxscholar

WORKDIR /app

COPY --from=builder /opt/venv /opt/venv
COPY --chown=voxscholar:voxscholar pyproject.toml REQUIREMENTS.md ./
COPY --chown=voxscholar:voxscholar src ./src
COPY --chown=voxscholar:voxscholar frontend ./frontend
COPY --chown=voxscholar:voxscholar alembic ./alembic
COPY --chown=voxscholar:voxscholar evals ./evals

RUN mkdir -p /app/data/uploads && chown -R voxscholar:voxscholar /app/data

USER voxscholar

EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=3s --retries=5 \
    CMD curl -fsS http://localhost:8000/api/v1/health/live || exit 1

CMD ["uvicorn", "voxscholar.main:app", "--host", "0.0.0.0", "--port", "8000"]
