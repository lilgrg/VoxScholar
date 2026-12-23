"""Initial VoxScholar schema (PostgreSQL 16 + pgvector 768d + tsvector).

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-21
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None

_INIT_DB_DIR = Path(__file__).resolve().parents[2] / "docker" / "init-db"


def upgrade() -> None:
    """Apply canonical extensions and initial schema DDL.

    Single source of truth: reuses the exact SQL scripts mounted into
    ``pgvector/pgvector:pg16`` so Docker init and Alembic never drift.
    """
    for filename in ("001_extensions.sql", "002_schema.sql"):
        sql = (_INIT_DB_DIR / filename).read_text(encoding="utf-8")
        op.execute(sql)


def downgrade() -> None:
    """Drop all domain tables, triggers, functions, and enum types."""
    op.execute(
        """
        DROP TABLE IF EXISTS eval_runs CASCADE;
        DROP TABLE IF EXISTS citations CASCADE;
        DROP TABLE IF EXISTS turns CASCADE;
        DROP TABLE IF EXISTS sessions CASCADE;
        DROP TABLE IF EXISTS child_chunks CASCADE;
        DROP TABLE IF EXISTS parent_chunks CASCADE;
        DROP TABLE IF EXISTS ingestion_jobs CASCADE;
        DROP TABLE IF EXISTS documents CASCADE;

        DROP FUNCTION IF EXISTS set_updated_at() CASCADE;

        DROP TYPE IF EXISTS eval_run_status;
        DROP TYPE IF EXISTS citation_verification_status;
        DROP TYPE IF EXISTS citation_source_kind;
        DROP TYPE IF EXISTS input_modality;
        DROP TYPE IF EXISTS turn_role;
        DROP TYPE IF EXISTS session_status;
        DROP TYPE IF EXISTS session_mode;
        DROP TYPE IF EXISTS ingestion_job_status;
        DROP TYPE IF EXISTS document_source_type;
        DROP TYPE IF EXISTS document_status;
        """
    )
