-- ============================================================================
-- VoxScholar (doc-pilot-research) — PostgreSQL 16 Initial Schema
-- Canonical embedding config: EMBEDDING_MODEL=BAAI/bge-base-en-v1.5, EMBEDDING_DIM=768
-- Aligned with DATABASE_SCHEMA.md v1.0
-- ============================================================================

CREATE OR REPLACE FUNCTION set_updated_at()
RETURNS TRIGGER AS $$
BEGIN
    NEW.updated_at = NOW();
    RETURN NEW;
END;
$$ LANGUAGE plpgsql;

-- Enumerated Types
DO $$ BEGIN
    CREATE TYPE document_status AS ENUM ('pending', 'processing', 'indexed', 'failed', 'archived');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE document_source_type AS ENUM ('upload', 'arxiv', 'semantic_scholar', 'web');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE ingestion_job_status AS ENUM (
        'queued', 'parsing', 'chunking', 'embedding', 'indexing', 'completed', 'failed', 'cancelled'
    );
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE session_mode AS ENUM ('voice', 'text', 'hybrid');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE session_status AS ENUM ('active', 'closed', 'archived');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE turn_role AS ENUM ('user', 'assistant', 'system');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE input_modality AS ENUM ('voice', 'text');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE citation_source_kind AS ENUM ('local_chunk', 'arxiv', 'semantic_scholar', 'web');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE citation_verification_status AS ENUM ('verified', 'unverified', 'contradicted');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

DO $$ BEGIN
    CREATE TYPE eval_run_status AS ENUM ('running', 'passed', 'failed', 'error');
EXCEPTION WHEN duplicate_object THEN NULL; END $$;

-- 1. documents — Canonical Registry & SHA-256 Deduplication
CREATE TABLE IF NOT EXISTS documents (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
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

    CONSTRAINT chk_documents_file_hash_hex CHECK (file_hash ~ '^[a-f0-9]{64}$'),
    CONSTRAINT chk_documents_filename_nonempty CHECK (btrim(filename) <> ''),
    CONSTRAINT chk_documents_file_size_nonneg CHECK (file_size_bytes >= 0),
    CONSTRAINT chk_documents_page_count_pos CHECK (page_count IS NULL OR page_count >= 1),
    CONSTRAINT chk_documents_mime_supported CHECK (
        source_type <> 'upload' OR mime_type IN (
            'application/pdf',
            'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
            'text/plain',
            'text/markdown',
            'text/x-markdown'
        )
    )
);

CREATE UNIQUE INDEX IF NOT EXISTS uq_documents_active_file_hash
    ON documents (file_hash) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_documents_status_created
    ON documents (status, created_at DESC) WHERE deleted_at IS NULL;
CREATE INDEX IF NOT EXISTS idx_documents_filename_trgm
    ON documents USING gin (filename gin_trgm_ops);
CREATE INDEX IF NOT EXISTS idx_documents_metadata_gin
    ON documents USING gin (metadata jsonb_path_ops);

DROP TRIGGER IF EXISTS trg_documents_updated_at ON documents;
CREATE TRIGGER trg_documents_updated_at
    BEFORE UPDATE ON documents
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 2. ingestion_jobs — Async Worker Queue & Idempotent State Tracking
CREATE TABLE IF NOT EXISTS ingestion_jobs (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id          UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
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

CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_doc_id
    ON ingestion_jobs (doc_id, created_at DESC);
CREATE INDEX IF NOT EXISTS idx_ingestion_jobs_queue
    ON ingestion_jobs (status, created_at ASC)
    WHERE status IN ('queued', 'parsing', 'chunking', 'embedding', 'indexing');

DROP TRIGGER IF EXISTS trg_ingestion_jobs_updated_at ON ingestion_jobs;
CREATE TRIGGER trg_ingestion_jobs_updated_at
    BEFORE UPDATE ON ingestion_jobs
    FOR EACH ROW EXECUTE FUNCTION set_updated_at();

-- 3. parent_chunks — Full Contextual Sections for Synthesis (FR-1.2, FR-1.3)
CREATE TABLE IF NOT EXISTS parent_chunks (
    id               UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id           UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_index     INTEGER NOT NULL,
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

CREATE INDEX IF NOT EXISTS idx_parent_chunks_doc_page
    ON parent_chunks (doc_id, page_start, page_end);
CREATE INDEX IF NOT EXISTS idx_parent_chunks_metadata_gin
    ON parent_chunks USING gin (metadata jsonb_path_ops);

-- 4. child_chunks — Dense Vector (768d) + Lexical Retrieval Units (FR-1.2, FR-1.3)
CREATE TABLE IF NOT EXISTS child_chunks (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    doc_id          UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
    parent_id       UUID NOT NULL REFERENCES parent_chunks(id) ON DELETE CASCADE,
    chunk_index     INTEGER NOT NULL,
    filename        TEXT NOT NULL,
    page_number     INTEGER NOT NULL,
    section_title   TEXT NOT NULL DEFAULT 'Untitled Section',
    content         TEXT NOT NULL,
    token_count     INTEGER NOT NULL,
    content_hash    CHAR(64) NOT NULL,
    embedding_model TEXT NOT NULL DEFAULT 'BAAI/bge-base-en-v1.5',
    embedding_dim   INTEGER NOT NULL DEFAULT 768,
    embedding       vector(768) NOT NULL,
    tsv             tsvector GENERATED ALWAYS AS (
                        setweight(to_tsvector('english', coalesce(section_title, '')), 'A') ||
                        setweight(to_tsvector('english', coalesce(content, '')), 'B')
                    ) STORED,
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    metadata        JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW(),

    CONSTRAINT uq_child_chunks_doc_model_index UNIQUE (doc_id, embedding_model, chunk_index),
    CONSTRAINT chk_child_page_number CHECK (page_number >= 1),
    CONSTRAINT chk_child_token_count CHECK (token_count > 0),
    CONSTRAINT chk_child_embedding_dim CHECK (embedding_dim = 768),
    CONSTRAINT chk_child_content_nonempty CHECK (btrim(content) <> '')
);

CREATE INDEX IF NOT EXISTS idx_child_chunks_doc_active
    ON child_chunks (doc_id, embedding_model) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_child_chunks_parent_id
    ON child_chunks (parent_id);
CREATE INDEX IF NOT EXISTS idx_child_chunks_embedding_hnsw
    ON child_chunks USING hnsw (embedding vector_cosine_ops)
    WITH (m = 16, ef_construction = 64)
    WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_child_chunks_tsv_gin
    ON child_chunks USING gin (tsv) WHERE is_active = TRUE;
CREATE INDEX IF NOT EXISTS idx_child_chunks_metadata_gin
    ON child_chunks USING gin (metadata jsonb_path_ops);

-- 5. sessions — Conversational & Voice Session State
CREATE TABLE IF NOT EXISTS sessions (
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

CREATE INDEX IF NOT EXISTS idx_sessions_status_active
    ON sessions (status, last_active_at DESC);
CREATE INDEX IF NOT EXISTS idx_sessions_active_docs_gin
    ON sessions USING gin (active_doc_ids);

-- 6. turns — Per-Turn Transcripts, Dual Outputs & Voice Latency Telemetry
CREATE TABLE IF NOT EXISTS turns (
    id                 UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id         UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    turn_index         INTEGER NOT NULL,
    role               turn_role NOT NULL,
    input_modality     input_modality NOT NULL DEFAULT 'voice',
    user_transcript    TEXT,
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
    CONSTRAINT chk_turns_spoken_no_markdown CHECK (
        spoken_brief IS NULL OR spoken_brief !~ '[*#|\[\]`]'
    )
);

CREATE INDEX IF NOT EXISTS idx_turns_session_created
    ON turns (session_id, turn_index ASC);
CREATE INDEX IF NOT EXISTS idx_turns_trace_id
    ON turns (trace_id) WHERE trace_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_turns_latency_analytics
    ON turns (created_at DESC, triggered_research, was_interrupted);

-- 7. citations — Verified Claim-to-Source Provenance
CREATE TABLE IF NOT EXISTS citations (
    id                  UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    turn_id             UUID NOT NULL REFERENCES turns(id) ON DELETE CASCADE,
    claim_id            TEXT NOT NULL,
    source_kind         citation_source_kind NOT NULL,
    doc_id              UUID REFERENCES documents(id) ON DELETE SET NULL,
    parent_chunk_id     UUID REFERENCES parent_chunks(id) ON DELETE SET NULL,
    child_chunk_id      UUID REFERENCES child_chunks(id) ON DELETE SET NULL,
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

CREATE INDEX IF NOT EXISTS idx_citations_turn_id ON citations (turn_id);
CREATE INDEX IF NOT EXISTS idx_citations_doc_id ON citations (doc_id) WHERE doc_id IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_citations_verification_status ON citations (verification_status);

-- 8. eval_runs — Offline Golden Dataset & CI/CD Regression History (FR-4.1)
CREATE TABLE IF NOT EXISTS eval_runs (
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
    completed_at            TIMESTAMPTZ
);
