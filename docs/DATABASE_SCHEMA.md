# Data & Retrieval Architecture — VoxScholar (`doc-pilot-research`)

> **Version:** 1.0 (MVP Architecture) · **Date:** December 21, 2026  
> **Source Requirements:** [REQUIREMENTS.md](file:///Users/lilgurung/Desktop/Projects/DoxScholar/REQUIREMENTS.md)  
> **Sibling Artifacts:** [ARCHITECTURE.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ARCHITECTURE.md) · [API_AND_WEBSOCKET_SPEC.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/API_AND_WEBSOCKET_SPEC.md) · [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md) · [ADRS_AND_ROADMAP.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ADRS_AND_ROADMAP.md) · [REPO_BLUEPRINT.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/REPO_BLUEPRINT.md)

---

## 1. Data Architecture Principles & Storage Choices

### 1.1 Unified Store for MVP: PostgreSQL 16 + `pgvector` + `tsvector`

Per [REQUIREMENTS.md](file:///Users/lilgurung/Desktop/Projects/DoxScholar/REQUIREMENTS.md) Section 5, VoxScholar uses a **single unified PostgreSQL 16 instance** equipped with `pgvector` (v0.7+) and native full-text search (`tsvector` + GIN) for MVP.

| Concern | MVP Choice | Rationale |
| :--- | :--- | :--- |
| Relational Metadata & Audit | PostgreSQL 16 | ACID guarantees across `documents`, `ingestion_jobs`, `parent_chunks`, `child_chunks`, `sessions`, `turns`, `citations`, `eval_runs`. |
| Dense Vector Retrieval | `pgvector` (`vector` + HNSW) | Eliminates dual-write consistency bugs between relational rows and vectors; supports transactional upsert/delete alongside `doc_id` filtering. |
| Lexical / Keyword Search | Native `tsvector` + GIN (`english` + `simple` fallback) | Zero extra infra; `ts_rank_cd` with length normalization provides fast BM25-style ranking for exact acronyms, RFC identifiers, and numeric citations. |
| Hybrid Fusion | Single-roundtrip SQL RRF | Reciprocal Rank Fusion executes inside Postgres in one query, keeping local retrieval p95 **< 80 ms** (assumption, within the ≤ 1,200 ms TTFA voice budget). |
| Agent State Checkpointing | `langgraph-checkpoint-postgres` | Reuses the same connection pool and backup pipeline; enables multi-turn resume and critic self-correction loop auditing. |
| Raw Artifact Storage | Local volume (`./data/uploads/`) in MVP; S3-compatible object store in Phase 2 | Keeps Docker Compose MVP self-contained and 100% local-capable. |

> [!NOTE]
> **Assumed Baseline Scale (MVP):** Up to 500–2,000 documents (~50,000–250,000 `child_chunks`), 10–50 concurrent WebSocket voice sessions, and a single workspace. All HNSW, memory, and pool tuning below targets this envelope.

### 1.2 PostgreSQL Extension & Memory Configuration

Recommended `postgresql.conf` overrides for a 4 vCPU / 8 GB RAM container (Docker Compose MVP):

```ini
shared_buffers = 2GB
work_mem = 64MB                 # Supports HNSW index builds & RRF sorts without disk spill
maintenance_work_mem = 1GB      # Critical for fast HNSW index construction
effective_cache_size = 5GB
max_connections = 100           # FastAPI pool (20) + LangGraph pool (10) + workers (10) + headroom
wal_level = replica             # Enables PITR / streaming replication later
max_parallel_workers_per_gather = 2
hnsw.ef_search = 64             # Session-level default; raise to 100-128 for eval/high-recall runs
```

### 1.3 Migration Trigger Criteria (PostgreSQL → Dedicated Vector DB / Search)

PostgreSQL 16 + `pgvector` remains the default until **two or more** of the following measured triggers occur on production/staging telemetry:

| Metric / Condition | Threshold Trigger | Recommended Target |
| :--- | :--- | :--- |
| Active `child_chunks` count | **> 2,000,000 rows** (~6 GB raw float32 vectors at 768d) | Dedicated Qdrant / Milvus cluster (or `pgvectorscale` DiskANN first) |
| Filtered hybrid retrieval p95 latency | **> 150 ms** for 7 consecutive days after index & `ef_search` tuning | Dedicated vector DB with pre-filtered payload HNSW or OpenSearch hybrid |
| True BM25 scoring deficit | Exact-match / legal / financial recall@10 lags benchmark by **> 8%** vs. BM25 | `pg_search` (ParadeDB) extension first, then OpenSearch/Elasticsearch |
| Concurrent ingestion + voice contention | Batch HNSW updates cause **> 20 ms** voice-query p99 jitter | Read replica for retrieval or decoupled vector store |
| Vector index rebuild time | `CREATE INDEX CONCURRENTLY` exceeds **30 minutes** | Sharded vector DB with rolling segment builds |

See [ADRS_AND_ROADMAP.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/ADRS_AND_ROADMAP.md) for the formal ADR governing this trade-off.

---

## 2. Entity-Relationship Diagram

The diagram below covers all eight core domain tables (`documents`, `ingestion_jobs`, `parent_chunks`, `child_chunks`, `sessions`, `turns`, `citations`, `eval_runs`). LangGraph checkpoint tables (`checkpoints`, `checkpoint_writes`, `checkpoint_blobs`) are managed in a dedicated `langgraph` schema (Section 6.2).

```mermaid
erDiagram
    DOCUMENTS ||--o{ INGESTION_JOBS : "processed by"
    DOCUMENTS ||--o{ PARENT_CHUNKS : "contains"
    DOCUMENTS ||--o{ CHILD_CHUNKS : "contains"
    PARENT_CHUNKS ||--o{ CHILD_CHUNKS : "aggregates"
    SESSIONS ||--o{ TURNS : "records"
    TURNS ||--o{ CITATIONS : "grounds claims with"
    DOCUMENTS ||--o{ CITATIONS : "cited in"
    PARENT_CHUNKS ||--o{ CITATIONS : "verified parent"
    CHILD_CHUNKS ||--o{ CITATIONS : "verified child"

    DOCUMENTS {
        uuid id PK
        text file_hash UK "SHA-256 hex (64 chars)"
        text filename
        text mime_type
        text source_type "upload | arxiv | semantic_scholar | web"
        text external_uri
        text storage_path
        bigint file_size_bytes
        int page_count
        text status "pending | processing | indexed | failed | archived"
        int schema_version
        jsonb metadata
        timestamptz created_at
        timestamptz updated_at
        timestamptz deleted_at
    }

    INGESTION_JOBS {
        uuid id PK
        uuid doc_id FK
        text idempotency_key UK
        text status "queued | parsing | chunking | embedding | indexing | completed | failed | cancelled"
        int attempt_count
        int max_attempts
        text parser_engine "docling"
        text parser_version
        text embedding_model
        int embedding_dim
        int pages_processed
        int chunks_created
        text error_code
        text error_message
        jsonb stats
        timestamptz started_at
        timestamptz completed_at
        timestamptz created_at
        timestamptz updated_at
    }

    PARENT_CHUNKS {
        uuid id PK
        uuid doc_id FK
        int parent_index
        text filename "FR-1.3 denormalized"
        int page_start "FR-1.3 page_number anchor"
        int page_end
        text section_title "FR-1.3 heading path"
        text content_markdown
        text content_plain
        int token_count
        text content_hash
        jsonb metadata
        timestamptz created_at
    }

    CHILD_CHUNKS {
        uuid id PK
        uuid doc_id FK
        uuid parent_id FK
        int chunk_index
        text filename "FR-1.3 denormalized"
        int page_number "FR-1.3"
        text section_title "FR-1.3"
        text content
        int token_count
        text content_hash
        text embedding_model
        int embedding_dim
        vector embedding "pgvector HNSW"
        tsvector tsv "GIN full-text"
        bool is_active
        jsonb metadata
        timestamptz created_at
    }

    SESSIONS {
        uuid id PK
        text title
        text mode "voice | text | hybrid"
        uuid[] active_doc_ids
        text llm_model
        text stt_provider
        text tts_provider
        text status "active | closed | archived"
        jsonb settings
        timestamptz created_at
        timestamptz last_active_at
        timestamptz expires_at
    }

    TURNS {
        uuid id PK
        uuid session_id FK
        int turn_index
        text role "user | assistant | system"
        text input_modality "voice | text"
        text user_transcript
        text spoken_brief "zero Markdown"
        text research_memo "Markdown + inline citations"
        text[] sub_queries
        int critic_iterations
        bool triggered_research
        bool was_interrupted
        int ttfa_ms
        int total_latency_ms
        text trace_id
        jsonb metadata
        timestamptz created_at
    }

    CITATIONS {
        uuid id PK
        uuid turn_id FK
        text claim_id
        text source_kind "local_chunk | arxiv | semantic_scholar | web"
        uuid doc_id FK "nullable for external"
        uuid parent_chunk_id FK "nullable for external"
        uuid child_chunk_id FK "nullable for external"
        text citation_label "[filename, p. X]"
        text filename
        int page_number
        text section_title
        text external_url
        text quote_excerpt
        real retrieval_score
        real rrf_score
        text verification_status "verified | unverified | contradicted"
        jsonb metadata
        timestamptz created_at
    }

    EVAL_RUNS {
        uuid id PK
        text run_name
        text git_commit_sha
        text dataset_path
        text dataset_version
        text status "running | passed | failed | error"
        text llm_model
        text embedding_model
        real faithfulness_score
        real answer_relevancy_score
        real context_precision_score
        real citation_existence_rate
        real zero_markdown_pass_rate
        int ttfa_p50_ms
        int ttfa_p95_ms
        int total_cases
        int passed_cases
        jsonb gate_thresholds
        jsonb summary_metrics
        text trace_project_url
        timestamptz started_at
        timestamptz completed_at
    }
```

---

## 3. Full PostgreSQL 16 DDL

Save as `backend/migrations/001_initial_schema.sql` (managed via Alembic in `REPO_BLUEPRINT.md`).

> [!IMPORTANT]
> **Embedding Dimension Strategy:** `pgvector`'s HNSW index requires a fixed dimension on the indexed column. Below, `embedding` is declared as `vector(768)` (matching local defaults like `nomic-embed-text` / `BAAI/bge-base-en-v1.5`). Section 3.2 defines the exact zero-downtime migration pattern when swapping to `1024`, `1536` (`text-embedding-3-small`), or `3072` dimensions via `.env` (NFR: Modularity / Swappability).

```sql
-- ============================================================================
-- VoxScholar (doc-pilot-research) — PostgreSQL 16 Initial Schema
-- Extensions: pgcrypto, vector (pgvector >= 0.7), pg_trgm
-- ============================================================================

CREATE EXTENSION IF NOT EXISTS pgcrypto;
CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pg_trgm;

-- Dedicated schema for LangGraph PostgresSaver checkpoint tables
CREATE SCHEMA IF NOT EXISTS langgraph;

-- Helper trigger for automatic updated_at timestamps
CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- ============================================================================
-- Enumerated Types
-- ============================================================================

CREATE TYPE document_status AS ENUM (
    'pending',
    'processing',
    'indexed',
    'failed',
    'archived'
);

CREATE TYPE document_source_type AS ENUM (
    'upload',
    'arxiv',
    'semantic_scholar',
    'web'
);

CREATE TYPE ingestion_job_status AS ENUM (
    'queued',
    'parsing',
    'chunking',
    'embedding',
    'indexing',
    'completed',
    'failed',
    'cancelled'
);

CREATE TYPE session_mode AS ENUM ('voice', 'text', 'hybrid');
CREATE TYPE session_status AS ENUM ('active', 'closed', 'archived');
CREATE TYPE turn_role AS ENUM ('user', 'assistant', 'system');
CREATE TYPE input_modality AS ENUM ('voice', 'text');
CREATE TYPE citation_source_kind AS ENUM (
    'local_chunk',
    'arxiv',
    'semantic_scholar',
    'web'
);
CREATE TYPE citation_verification_status AS ENUM (
    'verified',
    'unverified',
    'contradicted'
);
CREATE TYPE eval_run_status AS ENUM ('running', 'passed', 'failed', 'error');

-- ============================================================================
-- 1. documents — Canonical Registry & SHA-256 Deduplication
-- ============================================================================

CREATE TABLE documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    -- SHA-256 hex digest of raw file bytes for strict deduplication
    file_hash       CHAR(64) NOT NULL,
    filename        TEXT NOT NULL,
    mime_type       TEXT NOT NULL,
    source_type     document_source_type NOT NULL DEFAULT 'upload',
    external_uri    TEXT,
    storage_path    TEXT,
    file_size_bytes BIGINT NOT NULL,
    page_count      INTEGER,
    status          document_status NOT NULL DEFAULT 'pending',
    schema_version  INTEGER NOT NULL DEFAULT 1,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    deleted_at      TIMESTAMPTZ,

    CONSTRAINT chk_documents_file_hash_hex
        CHECK (file_hash ~ '^[a-f0-9]{64}$'),
    CONSTRAINT chk_documents_filename_nonempty
        CHECK (btrim(filename) <> ''),
    CONSTRAINT chk_documents_file_size_nonneg
        CHECK (file_size_bytes >= 0),
    CONSTRAINT chk_documents_page_count_pos
        CHECK (page_count IS NULL OR page_count >= 1),
    CONSTRAINT chk_documents_mime_supported
        CHECK (
            source_type <> 'upload' OR mime_type IN (
                'application/pdf',
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
                'text/plain',
                'text/markdown',
                'text/x-markdown'
            )
        )
);

-- Deduplicate active (non-soft-deleted) documents by SHA-256 content hash
CREATE UNIQUE INDEX uq_documents_active_file_hash
    ON documents (file_hash)
    WHERE deleted_at IS NULL;

CREATE INDEX idx_documents_status_created
    ON documents (status, created_at DESC)
    WHERE deleted_at IS NULL;

CREATE INDEX idx_documents_filename_trgm
    ON documents USING gin (filename gin_trgm_ops);

CREATE INDEX idx_documents_metadata_gin
    ON documents USING gin (metadata jsonb_path_ops);

CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================================
-- 2. ingestion_jobs — Async Worker Queue & Idempotent State Tracking
-- ============================================================================

CREATE TABLE ingestion_jobs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id          UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    -- Composite key e.g. sha256(file_hash || ':' || parser_version || ':' || embedding_model)
    idempotency_key TEXT NOT NULL,
    status          ingestion_job_status NOT NULL DEFAULT 'queued',
    attempt_count   INTEGER NOT NULL DEFAULT 0,
    max_attempts    INTEGER NOT NULL DEFAULT 3,
    parser_engine   TEXT NOT NULL DEFAULT 'docling',
    parser_version  TEXT NOT NULL,
    embedding_model TEXT NOT NULL,
    embedding_dim   INTEGER NOT NULL,
    pages_processed INTEGER NOT NULL DEFAULT 0,
    chunks_created  INTEGER NOT NULL DEFAULT 0,
    error_code      TEXT,
    error_message   TEXT,
    stats           JSONB NOT NULL DEFAULT '{}'::jsonb,
    started_at      TIMESTAMPTZ,
    completed_at    TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_ingestion_jobs_idempotency_key UNIQUE (idempotency_key),
    CONSTRAINT chk_ingestion_attempts CHECK (attempt_count >= 0 AND max_attempts >= 1),
    CONSTRAINT chk_ingestion_embedding_dim CHECK (embedding_dim > 0),
    CONSTRAINT chk_ingestion_counts CHECK (pages_processed >= 0 AND chunks_created >= 0)
);

CREATE INDEX idx_ingestion_jobs_doc_id
    ON ingestion_jobs (doc_id, created_at DESC);

CREATE INDEX idx_ingestion_jobs_queue
    ON ingestion_jobs (status, created_at ASC)
    WHERE status IN ('queued', 'parsing', 'chunking', 'embedding', 'indexing');

CREATE TRIGGER trg_ingestion_jobs_updated_at
    BEFORE UPDATE ON ingestion_jobs
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- ============================================================================
-- 3. parent_chunks — Full Contextual Sections for Synthesis (FR-1.2, FR-1.3)
-- ============================================================================

CREATE TABLE parent_chunks (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id           UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_index     INTEGER NOT NULL,
    -- FR-1.3 required denormalized metadata for zero-join citation verification
    filename         TEXT NOT NULL,
    page_start       INTEGER NOT NULL,
    page_end         INTEGER NOT NULL,
    section_title    TEXT NOT NULL DEFAULT 'Untitled Section',
    content_markdown TEXT NOT NULL,
    content_plain    TEXT NOT NULL,
    token_count      INTEGER NOT NULL,
    content_hash     CHAR(64) NOT NULL,
    metadata         JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_parent_chunks_doc_index UNIQUE (doc_id, parent_index),
    CONSTRAINT chk_parent_pages CHECK (page_start >= 1 AND page_end >= page_start),
    CONSTRAINT chk_parent_tokens CHECK (token_count > 0),
    CONSTRAINT chk_parent_content_nonempty CHECK (btrim(content_markdown) <> '')
);

CREATE INDEX idx_parent_chunks_doc_page
    ON parent_chunks (doc_id, page_start, page_end);

CREATE INDEX idx_parent_chunks_metadata_gin
    ON parent_chunks USING gin (metadata jsonb_path_ops);

-- ============================================================================
-- 4. child_chunks — Dense Vector + Lexical Retrieval Units (FR-1.2, FR-1.3)
-- ============================================================================

CREATE TABLE child_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id          UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id       UUID NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    -- FR-1.3 mandatory metadata columns
    filename        TEXT NOT NULL,
    page_number     INTEGER NOT NULL,
    section_title   TEXT NOT NULL DEFAULT 'Untitled Section',
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    content_hash    CHAR(64) NOT NULL,
    -- Embedding versioning to prevent silent cross-model cosine comparisons
    embedding_model TEXT NOT NULL,
    embedding_dim   INTEGER NOT NULL DEFAULT 768,
    embedding       vector(768) NOT NULL,
    -- Generated tsvector weighting section_title ('A') higher than body ('B')
    tsv             tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', coalesce(section_title, '')), 'A') ||
                        setweight(to_tsvector('english', coalesce(content, '')), 'B')
                    ) STORED,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_child_chunks_doc_model_index
        UNIQUE (doc_id, embedding_model, chunk_index),
    CONSTRAINT chk_child_page_number CHECK (page_number >= 1),
    CONSTRAINT chk_child_token_count CHECK (token_count > 0),
    CONSTRAINT chk_child_embedding_dim CHECK (embedding_dim = 768),
    CONSTRAINT chk_child_content_nonempty CHECK (btrim(content) <> '')
);

-- B-tree indexes for document scoping & active-model filtering
CREATE INDEX idx_child_chunks_doc_active
    ON child_chunks (doc_id, embedding_model)
    WHERE is_active = TRUE;

CREATE INDEX idx_child_chunks_parent_id
    ON child_chunks (parent_id);

-- HNSW index tuned for MVP recall >= 0.96 & low query latency (< 30 ms ANN)
-- Partial index excludes inactive chunks during model re-indexing cutovers
CREATE INDEX idx_child_chunks_embedding_hnsw
    ON child_chunks
    USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE is_active = TRUE;

-- GIN index for BM25-style full-text ranking (ts_rank_cd)
CREATE INDEX idx_child_chunks_tsv_gin
    ON child_chunks
    USING gin (tsv)
    WHERE is_active = TRUE;

-- JSONB metadata index (e.g., table flags, bounding boxes, OCR confidence)
CREATE INDEX idx_child_chunks_metadata_gin
    ON child_chunks
    USING gin (metadata jsonb_path_ops);

-- ============================================================================
-- 5. sessions — Conversational & Voice Session State
-- ============================================================================

CREATE TABLE sessions (
    id             UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    title          TEXT NOT NULL DEFAULT 'New Research Session',
    mode           session_mode NOT NULL DEFAULT 'voice',
    active_doc_ids UUID[] NOT NULL DEFAULT '{}'::uuid[],
    llm_model      TEXT NOT NULL,
    stt_provider   TEXT,
    tts_provider   TEXT,
    status         session_status NOT NULL DEFAULT 'active',
    settings       JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at     TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    last_active_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    expires_at     TIMESTAMPTZ
);

CREATE INDEX idx_sessions_status_active
    ON sessions (status, last_active_at DESC);

CREATE INDEX idx_sessions_active_docs_gin
    ON sessions USING gin (active_doc_ids);

-- ============================================================================
-- 6. turns — Per-Turn Transcripts, Dual Outputs & Voice Latency Telemetry
-- ============================================================================

CREATE TABLE turns (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id         UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index         INTEGER NOT NULL,
    role               turn_role NOT NULL,
    input_modality     input_modality NOT NULL DEFAULT 'voice',
    user_transcript    TEXT,
    -- FR-2.4 & NFR: Spoken brief must contain zero raw Markdown (*, #, |, [)
    spoken_brief       TEXT,
    research_memo      TEXT,
    sub_queries        TEXT[] NOT NULL DEFAULT '{}'::text[],
    critic_iterations  INTEGER NOT NULL DEFAULT 0,
    triggered_research BOOLEAN NOT NULL DEFAULT FALSE,
    was_interrupted    BOOLEAN NOT NULL DEFAULT FALSE,
    ttfa_ms            INTEGER,
    total_latency_ms   INTEGER,
    trace_id           TEXT,
    metadata           JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_turns_session_index UNIQUE (session_id, turn_index),
    CONSTRAINT chk_turns_index_nonneg CHECK (turn_index >= 0),
    CONSTRAINT chk_turns_critic_bounds CHECK (critic_iterations BETWEEN 0 AND 2),
    CONSTRAINT chk_turns_latency_nonneg CHECK (
        (ttfa_ms IS NULL OR ttfa_ms >= 0) AND
        (total_latency_ms IS NULL OR total_latency_ms >= 0)
    ),
    -- Defense-in-depth NFR guard: reject raw Markdown symbols in spoken_brief
    CONSTRAINT chk_turns_spoken_no_markdown CHECK (
        spoken_brief IS NULL OR spoken_brief !~ '[*#|\[\]`]'
    )
);

CREATE INDEX idx_turns_session_created
    ON turns (session_id, turn_index ASC);

CREATE INDEX idx_turns_trace_id
    ON turns (trace_id)
    WHERE trace_id IS NOT NULL;

CREATE INDEX idx_turns_latency_analytics
    ON turns (created_at DESC, triggered_research, was_interrupted);

-- ============================================================================
-- 7. citations — Verified Claim-to-Source Provenance (NFR: 100% Grounding)
-- ============================================================================

CREATE TABLE citations (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    turn_id             UUID NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    claim_id            TEXT NOT NULL,
    source_kind         citation_source_kind NOT NULL,
    doc_id              UUID REFERENCES documents(id) ON DELETE SET NULL,
    parent_chunk_id     UUID REFERENCES parent_chunks(id) ON DELETE SET NULL,
    child_chunk_id      UUID REFERENCES child_chunks(id) ON DELETE SET NULL,
    -- Canonical display tag e.g. "[attention_paper.pdf, p. 4]"
    citation_label      TEXT NOT NULL,
    filename            TEXT,
    page_number         INTEGER,
    section_title       TEXT,
    external_url        TEXT,
    quote_excerpt       TEXT NOT NULL,
    retrieval_score     REAL,
    rrf_score           REAL,
    verification_status citation_verification_status NOT NULL DEFAULT 'unverified',
    metadata            JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at          TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT chk_citations_provenance_integrity CHECK (
        (source_kind = 'local_chunk'
            AND doc_id IS NOT NULL
            AND child_chunk_id IS NOT NULL
            AND filename IS NOT NULL
            AND page_number IS NOT NULL)
        OR
        (source_kind IN ('arxiv', 'semantic_scholar', 'web')
            AND external_url IS NOT NULL)
    ),
    CONSTRAINT chk_citations_page_pos CHECK (page_number IS NULL OR page_number >= 1)
);

CREATE INDEX idx_citations_turn_id
    ON citations (turn_id);

CREATE INDEX idx_citations_doc_id
    ON citations (doc_id)
    WHERE doc_id IS NOT NULL;

CREATE INDEX idx_citations_verification_status
    ON citations (verification_status);

-- ============================================================================
-- 8. eval_runs — Offline Golden Dataset & CI/CD Regression History (FR-4.1)
-- ============================================================================

CREATE TABLE eval_runs (
    id                      UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    run_name                TEXT NOT NULL,
    git_commit_sha          TEXT,
    dataset_path            TEXT NOT NULL DEFAULT 'evals/golden_dataset.json',
    dataset_version         TEXT NOT NULL,
    status                  eval_run_status NOT NULL DEFAULT 'running',
    llm_model               TEXT NOT NULL,
    embedding_model         TEXT NOT NULL,
    faithfulness_score      REAL,
    answer_relevancy_score  REAL,
    context_precision_score REAL,
    citation_existence_rate REAL,
    zero_markdown_pass_rate REAL,
    ttfa_p50_ms             INTEGER,
    ttfa_p95_ms             INTEGER,
    total_cases             INTEGER NOT NULL DEFAULT 0,
    passed_cases            INTEGER NOT NULL DEFAULT 0,
    gate_thresholds         JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_metrics         JSONB NOT NULL DEFAULT '{}'::jsonb,
    trace_project_url       TEXT,
    started_at              TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    completed_at            TIMESTAMPTZ,

    CONSTRAINT chk_eval_scores_unit CHECK (
        (faithfulness_score IS NULL OR faithfulness_score BETWEEN 0.0 AND 1.0) AND
        (answer_relevancy_score IS NULL OR answer_relevancy_score BETWEEN 0.0 AND 1.0) AND
        (context_precision_score IS NULL OR context_precision_score BETWEEN 0.0 AND 1.0) AND
        (citation_existence_rate IS NULL OR citation_existence_rate BETWEEN 0.0 AND 1.0) AND
        (zero_markdown_pass_rate IS NULL OR zero_markdown_pass_rate BETWEEN 0.0 AND 1.0)
    ),
    CONSTRAINT chk_eval_counts CHECK (
        total_cases >= 0 AND passed_cases >= 0 AND passed_cases <= total_cases
    )
);

CREATE INDEX idx_eval_runs_started_status
    ON eval_runs (started_at DESC, status);
```

### 3.1 HNSW & Full-Text Index Tuning Rationale

| Index | Parameters | Rationale & Trade-Off |
| :--- | :--- | :--- |
| `idx_child_chunks_embedding_hnsw` | `m = 16, ef_construction = 64`, `vector_cosine_ops` | Balances build speed and ~96%+ recall@10 for 50k–250k chunks at 768 dims (~400 MB RAM for 100k vectors). For legal/high-precision corpora, raise `m = 24, ef_construction = 128`. |
| Runtime `hnsw.ef_search` | `64` (live voice), `128` (deep research / eval) | Set via `SET LOCAL hnsw.ef_search = ...` inside the retrieval transaction to trade milliseconds for recall per query path. |
| `idx_child_chunks_tsv_gin` | `GENERATED ALWAYS AS ... STORED`, `english` dictionary | Weight `'A'` (1.0) on `section_title` and `'B'` (0.4) on `content` boosts heading matches. Add a `simple` config column in Phase 2 if non-English docs or dense code identifiers dominate. |
| Partial `WHERE is_active = TRUE` | Applied to HNSW & GIN | Excludes superseded embedding versions during zero-downtime re-indexing so live queries never scan inactive rows. |

### 3.2 Handling Embedding Model & Dimension Changes

Because `pgvector` HNSW indexes enforce a single vector dimension per column, VoxScholar handles model swaps via **blue/green versioned re-indexing**:

1. **Same Dimension Swap** (e.g., `BAAI/bge-base-en-v1.5` → `nomic-embed-text-v1.5`, both 768d):
   - Insert new `child_chunks` rows with `embedding_model = 'nomic-embed-text-v1.5'` and `is_active = FALSE` (allowed by `UNIQUE (doc_id, embedding_model, chunk_index)`).
   - After all documents finish embedding, execute a single atomic cutover transaction:
     ```sql
     BEGIN;
     UPDATE child_chunks SET is_active = FALSE WHERE embedding_model = 'bge-base-en-v1.5';
     UPDATE child_chunks SET is_active = TRUE  WHERE embedding_model = 'nomic-embed-text-v1.5';
     COMMIT;
     ```
   - Live queries always filter `WHERE embedding_model = $current_model AND is_active = TRUE`.
   - Old model rows are purged asynchronously once the new model passes the offline eval gate (`EVAL_AND_OBSERVABILITY.md`).

2. **Dimension Change** (e.g., 768d → 1536d `text-embedding-3-small`):
   - Create a versioned sibling table `child_chunks_v2` (with `embedding vector(1536)` and matching HNSW/GIN indexes) or add a separate column `embedding_1536 vector(1536)` with its own partial HNSW index.
   - Backfill all `documents` from persisted `parent_chunks` (skipping Docling re-parse!).
   - Flip the active table/column pointer in application config (`EMBEDDING_TABLE_VIEW` or Alembic migration swapping `RENAME TABLE` inside a brief metadata transaction).

> [!TIP]
> Persisting `parent_chunks.content_markdown` and `content_plain` decouples **parsing** (CPU-heavy Docling) from **embedding** (GPU/API-bound), making embedding model experiments ~10× faster.

### 3.3 SHA-256 Deduplication Behavior on Upload

When `POST /api/v1/documents/ingest` receives a file:
1. Stream the upload in 1 MB chunks while computing `file_hash = hashlib.sha256(bytes).hexdigest()`.
2. Query `documents WHERE file_hash = $1 AND deleted_at IS NULL`:
   - If found with `status = 'indexed'`: return `200 OK` (idempotent duplicate) with existing `doc_id` and `duplicate: true`.
   - If found with `status = 'processing'` or `'pending'`: return `202 Accepted` with the active `ingestion_job_id`.
   - If found with `status = 'failed'`: create a new `ingestion_jobs` row with incremented attempt/new idempotency key and re-queue.
   - If soft-deleted (`deleted_at IS NOT NULL`): allowed to insert a fresh active record (`uq_documents_active_file_hash` is partial).

---

## 4. Docling Ingestion & Hierarchical Chunking Strategy

### 4.1 Multi-Format Parsing Pipeline (FR-1.1)

```mermaid
flowchart LR
    A["Upload Stream (PDF / DOCX / TXT / MD)"] --> B["SHA-256 Hash & MIME Sniffing"]
    B --> C{"Duplicate Active Hash?"}
    C -- "Yes" --> D["Return Existing doc_id"]
    C -- "No" --> E["Persist Raw File & Create ingestion_job"]
    E --> F{"File Format Router"}
    F -- "PDF / DOCX" --> G["Docling DocumentConverter"]
    G --> H{"Low Text Density? (< 40 chars/page)"}
    H -- "Yes (Scanned PDF)" --> I["Docling OCR Fallback (RapidOCR / Tesseract)"]
    H -- "No" --> J["Structured DoclingDocument AST"]
    I --> J
    F -- "TXT / MD" --> K["UTF-8 Decoder + Heading AST Parser"]
    J --> L["Markdown Serializer (Tables + Reading Order)"]
    K --> L
    L --> M["Parent Chunker (Full Sections)"]
    M --> N["Child Chunker (Dense Windows + Overlap)"]
    N --> O["Batch Embedding Worker"]
    O --> P["Atomic Postgres Upsert + Mark indexed"]
```

Format-specific handling rules:

| Format | Parser Path | Multi-Column, Tables & Headings Handling | Failure / Edge-Case Handling |
| :--- | :--- | :--- | :--- |
| **PDF** (digital) | `docling` (`PdfPipelineOptions(do_table_structure=True, do_ocr=False)`) | Layout model preserves multi-column reading order; tables emitted as GitHub Flavored Markdown tables with header rows repeated if split across pages; heading hierarchy (`#`, `##`, `###`) mapped to `section_title` breadcrumbs. | Encrypted/password-protected PDFs fail fast with `error_code = 'PDF_ENCRYPTED'`. Corrupted xref streams fail with `PDF_CORRUPT`. |
| **PDF** (scanned / image-only) | `docling` with `do_ocr=True` (MVP assumption: RapidOCR/EasyOCR or Tesseract fallback) | Triggered per-page when extracted native text density < 40 chars/page; `metadata.ocr_used = true` and `metadata.ocr_confidence` stored per chunk. | Pages exceeding timeout (30s/page) fall back to partial text + warning logged in `ingestion_jobs.stats`. |
| **DOCX** | `docling` (`MsWordDocumentBackend`) | Preserves Heading 1–6 styles, nested tables, bullet lists, and footnotes. Assigns synthetic `page_number` by explicit page breaks or ~500-word pagination when Word layout metadata is absent. | Embedded images are noted as `[Figure N: caption]` placeholders; Phase 2 may add VLM captioning. |
| **Markdown (`.md`)** | Direct AST parser (`markdown-it-py` / regex heading stack) | Exact heading tree becomes `section_title`; fenced code blocks and tables are treated as atomic blocks that must not be split mid-row. Default `page_number = 1` (or incremented on `---` / explicit page markers). | Invalid UTF-8 falls back to `chardet` / `latin-1` with warning. |
| **Plain Text (`.txt`)** | UTF-8 decoder + paragraph/blank-line splitter | Detects all-caps or numbered headings (`1.2 Methods`); assigns `page_number = 1` or form-feed (`\f`) page boundaries. | Empty/whitespace-only files fail with `error_code = 'EMPTY_DOCUMENT'`. |

### 4.2 Parent–Child Chunking Rules (FR-1.2 & FR-1.3)

| Parameter | Parent Chunk (`parent_chunks`) | Child Chunk (`child_chunks`) |
| :--- | :--- | :--- |
| **Target Size** | **800 – 1,500 tokens** (hard cap **2,048 tokens**) | **256 – 384 tokens** (hard cap **512 tokens**) |
| **Boundary Strategy** | Semantic section boundary (`H1`/`H2`/`H3` heading); keep tables intact inside parent whenever ≤ 2,048 tokens | Recursive split: paragraph → line → sentence → token window; **never split a Markdown table row** |
| **Overlap** | **0 tokens** (sections are disjoint; context preserved via heading path) | **64 tokens** (~15–20% overlap) strictly within the same parent chunk |
| **Tokenizer** | `tiktoken` (`cl100k_base`) or HuggingFace tokenizer matching active `embedding_model` | Same tokenizer as parent; cached singleton per worker |
| **Page-Boundary Handling** | Tracks exact `page_start` and `page_end` span | Assigned the **starting `page_number`** where the majority of the child's tokens appear; multi-page spans also store `metadata.page_end` |
| **Header Contextualization** | `section_title` stored as breadcrumb e.g. `"3. Methodology > 3.2 Ablation"` | Prepends `[doc_filename | section_title | p. X]` **only to the embedding input string** (not displayed prose) to sharpen semantic recall |
| **Tables** | Kept in full Markdown table format | If a table exceeds 384 tokens, split by groups of rows and **repeat the Markdown header + separator rows** in every child chunk (`metadata.is_table = true`) |

### 4.3 Idempotent Re-Ingestion Protocol

Re-ingestion is safe to trigger on parser upgrades, chunk-size changes, or retries after transient worker crashes:

1. Compute `idempotency_key = sha256(f"{file_hash}:{parser_version}:{embedding_model}:{chunker_version}")`.
2. Insert into `ingestion_jobs` with `ON CONFLICT (idempotency_key) DO NOTHING`. If a row already exists and is `completed`, return it immediately.
3. On actual re-parse (new `parser_version` or `chunker_version`), perform all inserts inside a **single database transaction** scoped to `doc_id`:
   - Delete stale `parent_chunks` for `doc_id` (only after new parsing + embedding succeeds in memory/staging) — or write under a new `schema_version` / temp staging list and swap.
   - Insert new `parent_chunks`, then batch-insert `child_chunks` (`execute_values` / `COPY`, batch size 200).
   - Update `documents.status = 'indexed'`, `documents.page_count`, `ingestion_jobs.status = 'completed'`.
4. If the worker crashes mid-embedding, no partial `child_chunks` become visible (`is_active = TRUE` is only committed at the end of the job).

### 4.4 Ingestion Job State Machine

```mermaid
stateDiagram-v2
    [*] --> queued : "POST /api/v1/documents/ingest"
    queued --> parsing : "Worker claims job (FOR UPDATE SKIP LOCKED)"
    queued --> cancelled : "User cancels upload"
    parsing --> chunking : "Docling AST extracted"
    parsing --> failed : "PDF_ENCRYPTED / PDF_CORRUPT / timeout"
    chunking --> embedding : "Parent + child chunks built"
    chunking --> failed : "EMPTY_DOCUMENT / parse invariant error"
    embedding --> indexing : "All vectors returned"
    embedding --> failed : "Embedding API error (after retries)"
    indexing --> completed : "Atomic TX commit + status='indexed'"
    indexing --> failed : "DB constraint / TX failure"
    failed --> queued : "Retry if attempt_count < max_attempts"
    completed --> [*]
    cancelled --> [*]
```

---

## 5. Hybrid Retrieval SQL Pattern

### 5.1 Reciprocal Rank Fusion (RRF) + Parent Chunk Hydration

The query below executes **both** dense cosine similarity (`pgvector`) and BM25-style full-text ranking (`ts_rank_cd`) in a single roundtrip, fuses them with Reciprocal Rank Fusion (`k = 60`), applies optional `doc_id` scoping, deduplicates overlapping child hits per `parent_id`, and hydrates the full `parent_chunks` context required by the LangGraph Synthesizer and Critic.

```sql
-- Parameters:
--   $1 :: vector(768)   -- Query embedding from active embedding_model
--   $2 :: text          -- Active embedding_model name (e.g. 'nomic-embed-text-v1.5')
--   $3 :: text          -- Raw user query / sub-query text
--   $4 :: uuid[]        -- Optional doc_id filter (pass NULL to search entire corpus)
--   $5 :: integer       -- Candidate pool size per retriever (e.g. 40)
--   $6 :: integer       -- Final parent-hydrated results returned (e.g. 8)
--   $7 :: integer       -- RRF smoothing constant k (standard: 60)

WITH vector_candidates AS (
    SELECT
        cc.id,
        cc.doc_id,
        cc.parent_id,
        cc.filename,
        cc.page_number,
        cc.section_title,
        cc.content,
        1 - (cc.embedding <=> $1::vector(768)) AS cosine_similarity,
        ROW_NUMBER() OVER (ORDER BY cc.embedding <=> $1::vector(768) ASC) AS vec_rank
    FROM child_chunks cc
    JOIN documents d ON d.id = cc.doc_id
    WHERE cc.is_active = TRUE
      AND cc.embedding_model = $2
      AND d.deleted_at IS NULL
      AND d.status = 'indexed'
      AND ($4::uuid[] IS NULL OR cc.doc_id = ANY($4::uuid[]))
    ORDER BY cc.embedding <=> $1::vector(768) ASC
    LIMIT $5
),
lexical_query AS (
    -- websearch_to_tsquery safely parses natural language, quotes, and negations
    SELECT websearch_to_tsquery('english', $3) AS q
),
lexical_candidates AS (
    SELECT
        cc.id,
        cc.doc_id,
        cc.parent_id,
        cc.filename,
        cc.page_number,
        cc.section_title,
        cc.content,
        -- Normalization flag 32 divides rank by (rank + 1) to bound scores in [0, 1)
        ts_rank_cd(cc.tsv, lq.q, 32) AS bm25_like_score,
        ROW_NUMBER() OVER (ORDER BY ts_rank_cd(cc.tsv, lq.q, 32) DESC) AS lex_rank
    FROM child_chunks cc
    JOIN documents d ON d.id = cc.doc_id
    CROSS JOIN lexical_query lq
    WHERE cc.is_active = TRUE
      AND cc.embedding_model = $2
      AND d.deleted_at IS NULL
      AND d.status = 'indexed'
      AND ($4::uuid[] IS NULL OR cc.doc_id = ANY($4::uuid[]))
      AND lq.q @@ cc.tsv
    ORDER BY ts_rank_cd(cc.tsv, lq.q, 32) DESC
    LIMIT $5
),
fused_children AS (
    SELECT
        COALESCE(v.id, l.id) AS child_chunk_id,
        COALESCE(v.doc_id, l.doc_id) AS doc_id,
        COALESCE(v.parent_id, l.parent_id) AS parent_id,
        COALESCE(v.filename, l.filename) AS filename,
        COALESCE(v.page_number, l.page_number) AS page_number,
        COALESCE(v.section_title, l.section_title) AS section_title,
        COALESCE(v.content, l.content) AS matched_child_content,
        v.cosine_similarity,
        l.bm25_like_score,
        v.vec_rank,
        l.lex_rank,
        -- Standard Reciprocal Rank Fusion formula
        COALESCE(1.0 / ($7 + v.vec_rank), 0.0) +
        COALESCE(1.0 / ($7 + l.lex_rank), 0.0) AS rrf_score
    FROM vector_candidates v
    FULL OUTER JOIN lexical_candidates l ON v.id = l.id
),
deduped_by_parent AS (
    -- Keep the highest-scoring child hit per parent_chunk to prevent redundant context
    SELECT DISTINCT ON (fc.parent_id)
        fc.*
    FROM fused_children fc
    ORDER BY fc.parent_id, fc.rrf_score DESC
)
SELECT
    dp.doc_id,
    dp.parent_id AS parent_chunk_id,
    dp.child_chunk_id,
    dp.filename,
    dp.page_number,
    pc.page_start,
    pc.page_end,
    dp.section_title,
    FORMAT('[%s, p. %s]', dp.filename, dp.page_number) AS citation_label,
    dp.matched_child_content,
    pc.content_markdown AS parent_context_markdown,
    pc.token_count AS parent_token_count,
    dp.cosine_similarity,
    dp.bm25_like_score,
    dp.vec_rank,
    dp.lex_rank,
    dp.rrf_score
FROM deduped_by_parent dp
JOIN parent_chunks pc ON pc.id = dp.parent_id
ORDER BY dp.rrf_score DESC
LIMIT $6;
```

### 5.2 Tuning & Edge-Case Behavior

| Scenario | Behavior / Guard |
| :--- | :--- |
| **Empty `websearch_to_tsquery`** (e.g., stopwords-only query) | `lexical_candidates` returns 0 rows; `FULL OUTER JOIN` degrades gracefully to pure vector ranking without error. |
| **Exact acronym / RFC / figure query** (e.g., `"FR-2.3"`, `"$14.2M"`) | `lexical_candidates` catches exact matches that dense embeddings may blur; consider boosting `lex_weight = 1.2` for numeric/identifier-heavy sub-queries. |
| **Small `doc_id` filter** (e.g., 1 document with 30 chunks) | HNSW post-filtering can miss rows if `ef_search` is small. In Postgres, if the filtered document set has `< 2,000` active chunks, either set `SET LOCAL hnsw.ef_search = 200` or rely on the `idx_child_chunks_doc_active` exact scan (faster & 100% recall). |
| **Latency Budget** | `vector_candidates` (15–30 ms) + `lexical_candidates` (5–15 ms) + join/hydration (2–5 ms) = **~25–50 ms typical**, leaving ample headroom under the **≤ 1,200 ms TTFA** voice target. |

### 5.3 Deduplication & 100% Citation Provenance Mapping

To satisfy the NFR in [REQUIREMENTS.md](file:///Users/lilgurung/Desktop/Projects/DoxScholar/REQUIREMENTS.md) (*"100% of factual claims must map to verified source metadata"*):

1. **Retrieval Envelope:** Every tool result returned by local hybrid retrieval carries an immutable provenance tuple: `(source_kind='local_chunk', doc_id, parent_chunk_id, child_chunk_id, filename, page_number, section_title, citation_label, rrf_score)`.
2. **External Sources:** ArXiv / Semantic Scholar / web tool hits carry `(source_kind, external_url, title, published_date, snippet)` and are deduplicated by normalized canonical URL / ArXiv ID.
3. **Cross-Sub-Query Deduplication:** When the Planner emits 2–6 sub-queries (FR-2.1), results are merged in Python by `parent_chunk_id` (retaining `max(rrf_score)` and the best `matched_child_content` excerpt).
4. **Post-Generation Verification Gate:** Before finalizing a turn, a deterministic verifier extracts every `[filename, p. X]` tag from `research_memo` and verifies it matches a row in the turn's retrieved provenance set. Verified claims are inserted into `citations` with `verification_status = 'verified'`; any unmatched tag is downgraded to `'unverified'` and triggers a Critic warning or CI failure in [EVAL_AND_OBSERVABILITY.md](file:///Users/lilgurung/.gemini/antigravity/brain/a1b2c215-66fd-4dd9-8cf1-7524558e34f0/EVAL_AND_OBSERVABILITY.md).

---

## 6. Session Persistence, LangGraph Checkpointing & Multi-Tenancy Evolution

### 6.1 Session & Turn Persistence

- Every WebSocket `/ws/voice` connection or REST chat request maps to a `sessions.id` (UUID), used as LangGraph's `thread_id`.
- `turns` rows are written asynchronously immediately after turn completion (non-blocking to audio streaming). If the user barges in via Silero VAD (FR-3.2), the partial turn is still persisted with `was_interrupted = TRUE` and the truncated `spoken_brief` actually delivered, ensuring accurate interruption-rate telemetry (FR-4.3).
- `turns.spoken_brief` carries a Postgres `CHECK` constraint (`!~ '[*#|\[\]`]'`) as a hard database-level backstop for the zero-Markdown speech NFR.

### 6.2 LangGraph Checkpointing (`langgraph` Schema)

VoxScholar uses `langgraph-checkpoint-postgres` (`AsyncPostgresSaver`) targeting the dedicated `langgraph` schema initialized in Section 3:

```python
# backend/app/agents/checkpointer.py
from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

async def create_checkpointer(dsn: str) -> tuple[AsyncConnectionPool, AsyncPostgresSaver]:
    pool = AsyncConnectionPool(
        conninfo=dsn,
        min_size=2,
        max_size=10,
        kwargs={
            "autocommit": True,
            "options": "-c search_path=langgraph,public",
        },
        open=False,
    )
    await pool.open()
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()  # Idempotently creates checkpoints / checkpoint_writes / checkpoint_blobs
    return pool, checkpointer
```

- **Why isolate in `langgraph` schema?** Allows independent retention pruning of bulky serialized graph state (BLOBs) without touching audit-grade `turns` and `citations` in `public`.
- **State Discipline:** Store `parent_chunk_id` and `child_chunk_id` references plus compact excerpts in graph checkpoints rather than duplicating full 2,048-token Markdown blobs across every Critic loop step.

### 6.3 Retention, Pruning & Backup Strategy

| Data Category | MVP Default Retention | Cleanup / Backup Policy |
| :--- | :--- | :--- |
| `documents`, `parent_chunks`, `child_chunks` | Indefinite until soft-deleted | Hard-delete soft-deleted rows after **30 days** (`DELETE FROM documents WHERE deleted_at < NOW() - INTERVAL '30 days'`), cascading chunks and removing raw files from `./data/uploads/`. |
| `sessions`, `turns`, `citations` | **90 days** rolling (configurable via `.env`) | Archive closed sessions to cold JSONL/Parquet or delete expired rows (`expires_at < NOW()`). |
| `langgraph.checkpoints*` | **14 days** active resume window | Scheduled nightly job deletes checkpoints whose `thread_id` corresponds to sessions inactive > 14 days. |
| `eval_runs` | **365 days** | Lightweight summary rows; retained for long-term regression charting. |
| **Backups (MVP)** | Daily `pg_dump -Fc` | Cron container dumps database + tarballs `./data/uploads/` to encrypted backup volume; 7 daily + 4 weekly snapshots. |
| **Backups (Phase 2)** | Continuous WAL archiving + PITR | Managed Postgres (RDS / Cloud SQL / Neon) with 30-day PITR and S3 versioning for raw documents. |

### 6.4 Multi-Tenancy Evolution: MVP vs. Phase 2 (`tenant_id` + RLS)

| Dimension | MVP (Single-Workspace) | Phase 2 (Multi-Tenant SaaS / Team Workspaces) |
| :--- | :--- | :--- |
| Isolation Model | Logical single workspace; no `tenant_id` column required | Shared-schema with mandatory `tenant_id UUID NOT NULL` on `documents`, `ingestion_jobs`, `parent_chunks`, `child_chunks`, `sessions`, `turns`, `citations`, `eval_runs` |
| Access Enforcement | Application-level repository queries | PostgreSQL **Row-Level Security (RLS)** enforced per transaction via `SET LOCAL app.tenant_id = '...'` |
| SHA-256 Deduplication | Global `uq_documents_active_file_hash (file_hash)` | Scoped per tenant: `uq_documents_tenant_file_hash (tenant_id, file_hash) WHERE deleted_at IS NULL` |
| Vector Search Isolation | Single active corpus + optional `doc_id` filter | `tenant_id` prepended to B-tree index; evaluate HNSW iterative scan (`hnsw.iterative_scan = relaxed_order` in pgvector ≥ 0.8) or per-tenant partitions if a single tenant exceeds 10% skew |

**Phase 2 RLS Migration Pattern (preview):**

```sql
ALTER TABLE documents ADD COLUMN tenant_id UUID NOT NULL REFERENCES tenants(id);
ALTER TABLE documents ENABLE ROW LEVEL SECURITY;

CREATE POLICY tenant_isolation_documents ON documents
    USING (tenant_id = current_setting('app.tenant_id', TRUE)::uuid)
    WITH CHECK (tenant_id = current_setting('app.tenant_id', TRUE)::uuid);
```

---

## 7. Failure Modes, Edge Cases & Acceptance Criteria

| Failure Mode / Edge Case | Mitigation |
| :--- | :--- |
| **Cross-model vector comparison bug** | `child_chunks` enforces `embedding_model` column + mandatory `$2` filter in RRF SQL. |
| **Orphaned raw files on failed DB commit** | Write raw file first; periodic GC worker deletes files in `./data/uploads/` not referenced by any `documents.storage_path` older than 1 hour. |
| **LLM hallucinates `[doc.pdf, p. 99]`** | Post-generation provenance verifier rejects tags missing from the turn's retrieved `(filename, page_number)` set before marking `verification_status = 'verified'`. |
| **Markdown leak into TTS buffer** | Dual guard: prompt instruction + regex sanitizer in Python (`API_AND_WEBSOCKET_SPEC.md`) + Postgres `CHECK` constraint `chk_turns_spoken_no_markdown`. |
| **Docling worker OOM on 300-page PDF** | Parse PDFs in page batches (e.g., 25 pages/batch) inside isolated worker subprocess with memory limits; update `ingestion_jobs.pages_processed` after each batch. |

### Concrete Acceptance Criteria (Milestone 1 Gate)

- [ ] `001_initial_schema.sql` applies cleanly on a fresh `pgvector/pgvector:pg16` container with zero warnings.
- [ ] Uploading the same PDF twice produces exactly **1** active `documents` row (`uq_documents_active_file_hash` enforced).
- [ ] Ingesting a multi-column PDF with tables populates `parent_chunks` (Markdown tables intact) and `child_chunks` (100% non-null `doc_id`, `filename`, `page_number`, `section_title`, `embedding`, `tsv`).
- [ ] Hybrid RRF SQL query executes in **< 80 ms p95** on a synthetic corpus of 50,000 `child_chunks` (768d) with `hnsw.ef_search = 64` and returns valid `citation_label` strings.
- [ ] Attempting to insert raw Markdown (`*`, `#`, `|`, `[`) into `turns.spoken_brief` fails with a Postgres check violation.
- [ ] Deleting a `documents` row cascades cleanly to `ingestion_jobs`, `parent_chunks`, and `child_chunks`, while `citations` sets FK references to `NULL` without breaking historical `turns`.
