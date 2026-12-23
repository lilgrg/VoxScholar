"""Domain records persisted by VoxScholar storage repositories."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import UTC, datetime
from typing import Any, Literal
from uuid import UUID, uuid4


def utc_now() -> datetime:
    """Return timezone-aware current UTC timestamp."""
    return datetime.now(UTC)


@dataclass(slots=True)
class DocumentRecord:
    """Top-level ingested document metadata record."""

    doc_id: UUID
    filename: str
    mime_type: str
    sha256: str
    size_bytes: int
    page_count: int = 1
    collection: str = "default"
    status: Literal["pending", "processing", "ready", "indexed", "failed", "archived"] = "indexed"
    metadata: dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)


@dataclass(slots=True)
class ParentChunkRecord:
    """Coarse section-level chunk returned to the LLM synthesizer for full context."""

    parent_chunk_id: UUID
    doc_id: UUID
    section_title: str
    content: str
    page_start: int = 1
    page_end: int = 1
    token_count: int = 0
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ChildChunkRecord:
    """Fine-grained searchable chunk holding dense embedding and lexical text."""

    child_chunk_id: UUID
    parent_chunk_id: UUID
    doc_id: UUID
    content: str
    embedding: list[float]
    page_number: int = 1
    section_title: str = ""
    token_count: int = 0
    chunk_index: int = 0
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class ParentContext:
    """Deduplicated parent-chunk retrieval result ranked by hybrid RRF score."""

    parent_chunk_id: UUID
    doc_id: UUID
    filename: str
    section_title: str
    page_number: int
    content: str
    score: float
    matched_child_id: UUID | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IngestionJobRecord:
    """Tracks lifecycle state of a sync or async document ingestion job."""

    job_id: UUID = field(default_factory=uuid4)
    doc_id: UUID = field(default_factory=uuid4)
    filename: str = ""
    status: Literal[
        "queued",
        "parsing",
        "chunking",
        "embedding",
        "indexing",
        "completed",
        "failed",
        "cancelled",
    ] = "queued"
    progress_pct: int = 0
    stage_detail: str | None = None
    page_count: int = 0
    parent_chunks: int = 0
    child_chunks: int = 0
    tables_extracted: int = 0
    processing_ms: int | None = None
    error_code: str | None = None
    error_message: str | None = None
    created_at: datetime = field(default_factory=utc_now)
    updated_at: datetime = field(default_factory=utc_now)
    completed_at: datetime | None = None


@dataclass(slots=True)
class TurnRecord:
    """Persisted conversational turn record for session history."""

    session_id: UUID
    turn_id: int
    input_modality: Literal["voice", "text"]
    user_transcript: str | None = None
    spoken_brief: str | None = None
    research_memo: str | None = None
    citations: list[dict[str, Any]] = field(default_factory=list)
    interrupted: bool = False
    ttfa_ms: int | None = None
    total_ms: int | None = None
    trace_id: str | None = None
    created_at: datetime = field(default_factory=utc_now)
