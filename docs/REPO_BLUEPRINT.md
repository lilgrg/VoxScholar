# Repository Blueprint — VoxScholar

**Version:** 1.0 (MVP Prototype)  
**Aligned With:** [REQUIREMENTS.md](file:///Users/lilgurung/Desktop/Projects/DoxScholar/REQUIREMENTS.md)  
**Related Artifacts:** [ARCHITECTURE.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ARCHITECTURE.md) · [DATABASE_SCHEMA.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/DATABASE_SCHEMA.md) · [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md) · [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md) · [ADRS_AND_ROADMAP.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ADRS_AND_ROADMAP.md)

---

## 1. Directory Tree

```text
voxscholar/
├── pyproject.toml                  # uv/PEP 621 deps, ruff, mypy, pytest, import-linter rules
├── uv.lock                         # Pinned lockfile for reproducible builds & CI
├── .env.example                    # Complete config template (local + cloud modes)
├── Makefile                        # Dev shortcuts (up, migrate, test, eval, lint)
├── .github/
│   └── workflows/
│       └── eval.yml                # Fast PR gate + nightly/release full eval gate
├── alembic/
│   ├── alembic.ini
│   ├── env.py
│   └── versions/                   # SQL/pgvector/tsvector schema migrations
├── docker/
│   ├── Dockerfile.app              # Multi-stage Python 3.11+ slim image (non-root)
│   ├── docker-compose.yml          # app + db (pgvector:pg16) + optional phoenix profile
│   └── init-db/
│       └── 001_extensions.sql      # CREATE EXTENSION IF NOT EXISTS vector, pg_trgm;
├── evals/
│   ├── golden_dataset.schema.json  # JSON Schema Draft 2020-12
│   ├── golden_dataset.json         # 40+ curated single-hop/multi-hop/contradiction/unanswerable cases
│   └── fixtures/                   # Pinned PDF/DOCX/MD test corpus
├── frontend/                       # Minimal Milestone 3 browser mic test client (zero-framework)
│   ├── index.html                  # Upload panel, state badge, transcript + memo renderer
│   ├── app.js                      # WebSocket PCM client + playback ring buffer + barge-in clear
│   └── pcm-worklet.js              # AudioWorklet resampling mic -> 16 kHz / 16-bit mono PCM
├── src/
│   └── voxscholar/
│       ├── __init__.py
│       ├── config.py               # Pydantic BaseSettings reading .env (fail-fast validation)
│       ├── main.py                 # FastAPI app factory, lifespan hooks, executor warmup
│       ├── api/
│       │   ├── __init__.py
│       │   ├── rest_documents.py   # POST /api/v1/documents/ingest, GET/DELETE status & list
│       │   ├── rest_research.py    # POST /api/v1/research/query (text-mode debug endpoint)
│       │   ├── rest_health.py      # GET /healthz, /readyz
│       │   ├── ws_voice.py         # WebSocket /ws/voice handler (binary PCM + JSON events)
│       │   └── schemas.py          # Pydantic request/response & WS frame contracts
│       ├── voice/
│       │   ├── __init__.py
│       │   ├── session.py          # VoiceSession state machine & generation_id fence
│       │   ├── vad.py              # Silero VAD wrapper + EOS & barge-in debounce logic
│       │   ├── router_ack.py       # Fast intent classifier + <1.0s think-out-loud ack audio
│       │   ├── speech_sanitizer.py # Deterministic Markdown stripper + TTS buffer validator
│       │   └── executors.py        # Bounded thread/process pools for isolated ML inference
│       ├── agent/
│       │   ├── __init__.py
│       │   ├── state.py            # LangGraph TypedDict/Pydantic ResearchState
│       │   ├── graph.py            # StateGraph wiring (planner -> retriever -> critic -> synth)
│       │   ├── nodes/
│       │   │   ├── planner.py      # Decomposes query into 2-6 targeted sub-queries
│       │   │   ├── retriever.py    # Hybrid local + external ArXiv/web search fan-out
│       │   │   ├── critic.py       # Contradiction/gap detector (<= 2 self-correction loops)
│       │   │   └── synthesizer.py  # Dual-format output (spoken_brief + research_memo)
│       │   ├── citations.py        # Citation extraction & DB metadata verification
│       │   └── prompts/            # Versioned system/node prompt templates
│       ├── ingestion/
│       │   ├── __init__.py
│       │   ├── parser.py           # Docling layout-aware PDF/DOCX/TXT/MD -> structured blocks
│       │   ├── chunker.py          # Hierarchical parent-section + child-chunk splitter
│       │   └── pipeline.py         # Async ingestion orchestrator + status updates
│       ├── storage/
│       │   ├── __init__.py
│       │   ├── db.py               # Async SQLAlchemy engine & session factory
│       │   ├── models.py           # ORM models (documents, parent_chunks, child_chunks, turns)
│       │   ├── repositories.py     # Hybrid RRF search (pgvector + tsvector) & metadata checks
│       │   └── checkpointer.py     # LangGraph Postgres checkpointer wiring
│       ├── providers/              # ONLY package allowed to import 3rd-party AI/ML SDKs
│       │   ├── __init__.py
│       │   ├── base.py             # Protocol interfaces (LLM, Embedding, STT, TTS, Search)
│       │   ├── factory.py          # Builds concrete providers from Settings (.env)
│       │   ├── llm/                # ollama.py, openai.py, anthropic.py, mock.py
│       │   ├── embedding/          # local_st.py, openai.py, mock.py
│       │   ├── stt/                # faster_whisper.py, deepgram.py, mock.py
│       │   ├── tts/                # kokoro.py, piper.py, elevenlabs.py, mock.py
│       │   └── search/             # arxiv.py, tavily.py, none.py
│       ├── evals/
│       │   ├── __init__.py
│       │   ├── validators.py       # Deterministic citation, zero-Markdown, latency validators
│       │   ├── metrics.py          # RAGAS / DeepEval judge wrappers
│       │   └── runner.py           # CLI entry point (python -m voxscholar.evals.runner)
│       └── observability/
│           ├── __init__.py
│           ├── tracing.py          # OTel TracerProvider + Phoenix/LangSmith OTLP exporters
│           ├── metrics.py          # OTel histograms/counters (TTFA, ack, frame drops, barge-in)
│           └── logging.py          # Structlog JSON logging with trace_id/session_id correlation
└── tests/
    ├── conftest.py                 # Shared fixtures (mock providers, async test DB)
    ├── unit/                       # Sanitizer, chunker, RRF math, citation validator, VAD debounce
    ├── contract/                   # Provider protocol tests, WS event schemas, golden schema check
    ├── integration/                # Ingestion -> Postgres hybrid search -> LangGraph round-trip
    └── load/
        └── test_ws_concurrency.py  # 10 concurrent WebSocket voice sessions frame-drop test
```

---

## 2. Complete `.env.example`

```dotenv
# ==============================================================================
# VoxScholar Environment Configuration (.env.example)
# Copy to .env and adjust. Supports 100% LOCAL or CLOUD/HYBRID modes.
# ==============================================================================

# --- App & Runtime ---
APP_ENV=development                       # development | staging | production
LOG_LEVEL=INFO                            # DEBUG | INFO | WARNING | ERROR
API_HOST=0.0.0.0
API_PORT=8000
MAX_WS_SESSIONS_PER_WORKER=10
MAX_UPLOAD_SIZE_MB=50
INGESTION_MAX_WORKERS=2
VOICE_ML_MAX_WORKERS=4

# --- Database (PostgreSQL 16 + pgvector) ---
DATABASE_URL=postgresql+asyncpg://voxscholar:voxscholar@localhost:5432/voxscholar
DB_POOL_SIZE=10
DB_MAX_OVERFLOW=10

# --- LLM Provider ---
# Options: ollama (local) | openai | anthropic | mock
LLM_PROVIDER=ollama
LLM_MODEL=qwen2.5:14b-instruct
LLM_TEMPERATURE=0.0
LLM_REQUEST_TIMEOUT_S=30
MAX_CRITIC_LOOPS=2
# Local Ollama:
OLLAMA_BASE_URL=http://localhost:11434
# Cloud LLM (uncomment when LLM_PROVIDER=openai or anthropic):
# OPENAI_API_KEY=sk-...
# ANTHROPIC_API_KEY=sk-ant-...

# --- Embedding Provider ---
# Options: local_st (local SentenceTransformers) | openai | mock
EMBEDDING_PROVIDER=local_st
EMBEDDING_MODEL=BAAI/bge-base-en-v1.5
EMBEDDING_DIM=768                         # Must match DB vector column dimension!
# Cloud Embedding example:
# EMBEDDING_PROVIDER=openai
# EMBEDDING_MODEL=text-embedding-3-small
# EMBEDDING_DIM=1536

# --- Speech-to-Text (STT) Provider ---
# Options: faster_whisper (local) | deepgram (cloud) | mock
STT_PROVIDER=faster_whisper
STT_MODEL=small                           # tiny | base | small | medium | large-v3
STT_DEVICE=cpu                            # cpu | cuda | auto
STT_COMPUTE_TYPE=int8                     # int8 | float16 | float32
STT_LANGUAGE=en
# Cloud STT (uncomment when STT_PROVIDER=deepgram):
# DEEPGRAM_API_KEY=dg-...

# --- Text-to-Speech (TTS) Provider ---
# Options: kokoro (local) | piper (local) | elevenlabs (cloud) | mock
TTS_PROVIDER=kokoro
TTS_MODEL=kokoro-82m
TTS_VOICE=af_heart
TTS_SAMPLE_RATE_HZ=16000
# Cloud TTS (uncomment when TTS_PROVIDER=elevenlabs):
# ELEVENLABS_API_KEY=el-...
# ELEVENLABS_VOICE_ID=...

# --- Voice Activity Detection (Silero VAD) ---
VAD_PROVIDER=silero
VAD_EOS_SILENCE_MS=550                    # Silence required to finalize user turn
VAD_BARGE_IN_THRESHOLD=0.75               # Higher threshold reduces speaker-echo false triggers
VAD_BARGE_IN_MIN_SPEECH_MS=180

# --- External Research Search ---
# Options: arxiv | tavily | none
EXTERNAL_SEARCH_PROVIDER=arxiv
EXTERNAL_SEARCH_TIMEOUT_S=4.0
EXTERNAL_SEARCH_MAX_RESULTS=5
# Cloud Web Search (optional):
# TAVILY_API_KEY=tvly-...

# --- Evaluation Harness (RAGAS / DeepEval) ---
EVAL_JUDGE_PROVIDER=openai                # openai | ollama | anthropic
EVAL_JUDGE_MODEL=gpt-4o-mini
EVAL_FAITHFULNESS_THRESHOLD=0.95

# --- Observability & Tracing ---
# Options: phoenix (local self-hosted default) | langsmith (cloud) | console | none
OTEL_EXPORTER=phoenix
OTEL_SERVICE_NAME=voxscholar-api
OTEL_EXPORTER_OTLP_ENDPOINT=http://localhost:4317
OTEL_LOG_CONTENT=false                    # Set true only for non-sensitive dev corpora
# Cloud LangSmith (uncomment when OTEL_EXPORTER=langsmith):
# LANGSMITH_TRACING=true
# LANGSMITH_API_KEY=lsv2_...
# LANGSMITH_PROJECT=voxscholar-mvp
```

---

## 3. Reference `docker/docker-compose.yml`

Includes core services (`db`, `app`) by default and an optional **`phoenix`** observability profile (`docker compose -f docker/docker-compose.yml --profile observability up -d`).

```yaml
name: voxscholar

services:
  db:
    image: pgvector/pgvector:pg16
    container_name: voxscholar-db
    restart: unless-stopped
    environment:
      POSTGRES_USER: ${POSTGRES_USER:-voxscholar}
      POSTGRES_PASSWORD: ${POSTGRES_PASSWORD:-voxscholar}
      POSTGRES_DB: ${POSTGRES_DB:-voxscholar}
    ports:
      - "5432:5432"
    volumes:
      - pgdata:/var/lib/postgresql/data
      - ./init-db:/docker-entrypoint-initdb.d:ro
    healthcheck:
      test: ["CMD-SHELL", "pg_isready -U ${POSTGRES_USER:-voxscholar} -d ${POSTGRES_DB:-voxscholar}"]
      interval: 5s
      timeout: 5s
      retries: 10
    command:
      - "postgres"
      - "-c"
      - "shared_buffers=512MB"
      - "-c"
      - "effective_cache_size=1536MB"
      - "-c"
      - "maintenance_work_mem=256MB"
      - "-c"
      - "max_connections=100"

  app:
    build:
      context: ..
      dockerfile: docker/Dockerfile.app
    container_name: voxscholar-app
    restart: unless-stopped
    env_file:
      - ../.env
    environment:
      DATABASE_URL: postgresql+asyncpg://${POSTGRES_USER:-voxscholar}:${POSTGRES_PASSWORD:-voxscholar}@db:5432/${POSTGRES_DB:-voxscholar}
      OTEL_EXPORTER_OTLP_ENDPOINT: http://phoenix:4317
    ports:
      - "8000:8000"
    volumes:
      - model_cache:/home/voxscholar/.cache
      - ../evals:/app/evals:ro
    depends_on:
      db:
        condition: service_healthy
    healthcheck:
      test: ["CMD", "curl", "-fsS", "http://localhost:8000/healthz"]
      interval: 10s
      timeout: 3s
      retries: 5
    extra_hosts:
      - "host.docker.internal:host-gateway" # Reach host-local Ollama easily

  phoenix:
    image: arizephoenix/phoenix:latest
    container_name: voxscholar-phoenix
    profiles: ["observability"]
    restart: unless-stopped
    ports:
      - "6006:6006" # Web UI & HTTP OTLP collector
      - "4317:4317" # gRPC OTLP collector
    environment:
      PHOENIX_WORKING_DIR: /data
    volumes:
      - phoenix_data:/data

volumes:
  pgdata:
  model_cache:
  phoenix_data:
```

> **Quick Start Commands:**
> * Core stack only: `docker compose -f docker/docker-compose.yml up -d --build`
> * Core + Arize Phoenix UI (`http://localhost:6006`): `docker compose -f docker/docker-compose.yml --profile observability up -d --build`

---

## 4. Coding Conventions & Module Boundary Rules

Enforce these rules automatically via `ruff`, `mypy --strict`, and `import-linter` in `pyproject.toml`:

1. **Strict Provider Isolation (`providers/` Boundary)**
   * **Forbidden:** Importing `openai`, `anthropic`, `ollama`, `faster_whisper`, `kokoro`, `piper`, `deepgram`, `elevenlabs`, `sentence_transformers`, `arxiv`, or `tavily` anywhere outside `src/voxscholar/providers/`.
   * All other modules depend strictly on `Protocol` interfaces in `voxscholar.providers.base` injected via `providers.factory`.
2. **Acyclic Package Dependency Graph**
   ```text
   api -> {voice, agent, ingestion, observability, config}
   voice -> {providers.base, observability}
   agent -> {storage.repositories, providers.base, voice.speech_sanitizer, observability}
   ingestion -> {storage.repositories, providers.base, observability}
   storage -> {config, observability}
   evals -> {agent, voice.speech_sanitizer, storage.repositories}
   providers -> {config, observability}
   ```
   * `storage/` must **never** import `agent/`, `voice/`, or `api/`.
   * `voice/` must **never** import `storage/` directly (audio turn state is coordinated in `api/ws_voice.py` or a thin orchestrator).
3. **No Blocking Calls on the Event Loop**
   * Every Docling parse, Faster-Whisper decode, Kokoro synthesis, and embedding call **must** be dispatched through `executors.py` (`asyncio.get_running_loop().run_in_executor(...)`).
   * Enforce `ruff` async rules (`ASYNC`) in CI.
4. **Explicit Typing & Structured Contracts**
   * Python `3.11+` type hints everywhere; `mypy --strict` must pass on `src/voxscholar/`.
   * All API payloads, WebSocket control frames, and LangGraph node outputs use Pydantic v2 models (`model_config = ConfigDict(extra="forbid")`).
5. **Single Canonical Audio Format Internally**
   * Canonical PCM format inside `voice/` and `/ws/voice`: **16,000 Hz, 16-bit signed little-endian (`pcm_s16le`), mono**. Providers with other native rates resample at the adapter boundary inside `providers/{stt,tts}/`.
6. **Observability & Error Hygiene**
   * Use `structlog` JSON logs; never call `print()`.
   * Never log raw PCM bytes or API keys. Wrap external calls in explicit timeouts and typed exceptions.
   * Every new LangGraph node or voice stage must create a child span matching the exact hierarchy in [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md).
7. **Module Depth, Strategic Design & Comments ([SOFTWARE_DESIGN_PRINCIPLES.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/SOFTWARE_DESIGN_PRINCIPLES.md))**
   * **Deep over shallow:** Avoid pass-through wrappers and premature 5-line helper fragmentation. Keep cohesive invariants together in a single readable module.
   * **Pull complexity downwards:** Absorb retries, resampling, framing (`AudioFrameCodec`), and edge-case clamping inside lower layers instead of pushing flags or `try/except` boilerplate onto callers.
   * **Comments explain *why* & contracts:** Every public `Protocol`/module docstring must state invariants, units, and edge-case behavior so callers never need to read the implementation to use it safely.
