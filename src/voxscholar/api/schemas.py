"""Pydantic v2 API and WebSocket protocol schemas for VoxScholar v1.0.

All wire contracts use ``ConfigDict(extra="forbid")`` so unexpected fields fail
loudly during development and contract testing. Canonical WebSocket invariants:
- Audio wire format: 16 kHz, 16-bit signed LE mono PCM (``s16le``).
- Downlink binary TTS header: 12-byte big-endian ``>III``
  (``turn_id``, ``generation_id``, ``seq``).
- Cancellation event type: ``tts_cancel`` (safe no-op if no turn is active).
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from voxscholar.config import (
    BINARY_TTS_HEADER_BYTES,
    CANONICAL_CHANNELS,
    CANONICAL_FRAME_DURATION_MS,
    CANONICAL_SAMPLE_RATE_HZ,
)


class StrictModel(BaseModel):
    """Base contract enforcing strict schema validation (no unknown fields)."""

    model_config = ConfigDict(extra="forbid")


# ==============================================================================
# Shared Error & Pagination Envelopes
# ==============================================================================


class ErrorDetail(StrictModel):
    """Standardized REST error payload body."""

    code: str
    message: str
    http_status: int = Field(ge=400, le=599)
    retryable: bool = False
    details: dict[str, Any] = Field(default_factory=dict)
    request_id: str | None = None
    trace_id: str | None = None
    timestamp: datetime


class ErrorEnvelope(StrictModel):
    """Top-level REST error wrapper."""

    error: ErrorDetail


class PaginationMeta(StrictModel):
    """Offset/limit pagination metadata."""

    total: int = Field(ge=0)
    limit: int = Field(ge=1)
    offset: int = Field(ge=0)
    has_more: bool


# ==============================================================================
# Health & Readiness Probes
# ==============================================================================


class HealthLiveResponse(StrictModel):
    """Response for ``GET /api/v1/health/live``."""

    status: Literal["ok"] = "ok"
    uptime_seconds: int = Field(ge=0)
    version: str


class HealthReadyResponse(StrictModel):
    """Response for ``GET /api/v1/health/ready``."""

    status: Literal["ready", "degraded", "unready"]
    checks: dict[str, Any]
    timestamp: datetime


# ==============================================================================
# Documents & Ingestion REST Schemas
# ==============================================================================


class DocumentStats(StrictModel):
    """Counters emitted after parsing/chunking/embedding a document."""

    page_count: int = Field(default=0, ge=0)
    parent_chunks: int = Field(default=0, ge=0)
    child_chunks: int = Field(default=0, ge=0)
    tables_extracted: int = Field(default=0, ge=0)
    processing_ms: int | None = Field(default=None, ge=0)


class DocumentIngestSyncResponse(StrictModel):
    """``200 OK`` response for synchronous ``POST /api/v1/documents/ingest``."""

    job_id: UUID
    doc_id: UUID
    filename: str
    mime_type: str
    sha256: str
    status: Literal["completed"] = "completed"
    collection: str = "default"
    stats: DocumentStats
    trace_id: str | None = None


class DocumentIngestAsyncResponse(StrictModel):
    """``202 Accepted`` response for asynchronous ``POST /api/v1/documents/ingest``."""

    job_id: UUID
    doc_id: UUID
    filename: str
    status: Literal["queued"] = "queued"
    status_url: str
    estimated_seconds: int = Field(default=30, ge=0)
    trace_id: str | None = None


class JobErrorInfo(StrictModel):
    """Error info attached to a failed ingestion job."""

    code: str
    message: str


class IngestionJobStatusResponse(StrictModel):
    """Response for ``GET /api/v1/documents/ingest/{job_id}``."""

    job_id: UUID
    doc_id: UUID
    filename: str
    status: Literal[
        "queued",
        "parsing",
        "chunking",
        "embedding",
        "indexing",
        "completed",
        "failed",
        "cancelled",
    ]
    progress_pct: int = Field(default=0, ge=0, le=100)
    stage_detail: str | None = None
    stats: DocumentStats = Field(default_factory=DocumentStats)
    error: JobErrorInfo | None = None
    created_at: datetime
    updated_at: datetime
    completed_at: datetime | None = None


class DocumentSummary(StrictModel):
    """List item returned by ``GET /api/v1/documents``."""

    doc_id: UUID
    filename: str
    mime_type: str
    size_bytes: int = Field(ge=0)
    page_count: int | None = Field(default=None, ge=1)
    parent_chunk_count: int = Field(default=0, ge=0)
    child_chunk_count: int = Field(default=0, ge=0)
    collection: str = "default"
    status: Literal["pending", "processing", "ready", "indexed", "failed", "archived"]
    created_at: datetime
    updated_at: datetime


class DocumentListResponse(StrictModel):
    """Paginated response for ``GET /api/v1/documents``."""

    items: list[DocumentSummary]
    pagination: PaginationMeta


class DocumentSectionOutline(StrictModel):
    """Parent-chunk section anchor inside a document detail response."""

    parent_chunk_id: UUID
    section_title: str
    page_start: int = Field(ge=1)
    page_end: int = Field(ge=1)
    child_chunk_count: int = Field(default=0, ge=0)


class DocumentDetailResponse(StrictModel):
    """Response for ``GET /api/v1/documents/{doc_id}``."""

    doc_id: UUID
    filename: str
    mime_type: str
    sha256: str
    size_bytes: int = Field(ge=0)
    page_count: int | None = Field(default=None, ge=1)
    collection: str = "default"
    status: Literal["pending", "processing", "ready", "indexed", "failed", "archived"]
    metadata: dict[str, Any] = Field(default_factory=dict)
    sections: list[DocumentSectionOutline] = Field(default_factory=list)
    created_at: datetime
    updated_at: datetime


class DocumentDeleteResponse(StrictModel):
    """Idempotent response for ``DELETE /api/v1/documents/{doc_id}``."""

    doc_id: UUID
    deleted: bool
    deleted_parent_chunks: int = Field(default=0, ge=0)
    deleted_child_chunks: int = Field(default=0, ge=0)
    trace_id: str | None = None


# ==============================================================================
# Research Query & Session History REST Schemas
# ==============================================================================


class CitationSchema(StrictModel):
    """Verified citation linking a claim to local chunk or external source."""

    citation_id: str
    source_type: Literal["local", "arxiv", "semantic_scholar", "web"]
    doc_id: UUID | None = None
    filename: str
    page_number: int = Field(ge=1)
    section_title: str | None = None
    chunk_id: UUID | None = None
    url: str | None = None
    snippet: str | None = None


class ContradictionSchema(StrictModel):
    """Detected cross-source claim conflict surfaced by the Critic node."""

    topic: str
    claim_a: str
    claim_b: str
    severity: Literal["low", "medium", "high"] = "medium"


class ResearchLatencyBreakdown(StrictModel):
    """Per-stage latency timings in milliseconds."""

    planner: int = Field(default=0, ge=0)
    retrieval: int = Field(default=0, ge=0)
    critic: int = Field(default=0, ge=0)
    synthesizer: int = Field(default=0, ge=0)
    total: int = Field(default=0, ge=0)


class ResearchQueryRequest(StrictModel):
    """Request body for ``POST /api/v1/research/query``."""

    query: str = Field(min_length=1, max_length=4000)
    session_id: UUID | None = None
    doc_ids: list[UUID] | None = None
    collection: str | None = None
    enable_external_search: bool = True
    max_critic_loops: int = Field(default=2, ge=0, le=2)
    include_debug_trace: bool = False


class ResearchQueryResponse(StrictModel):
    """Dual-format response for ``POST /api/v1/research/query``."""

    turn_id: int = Field(ge=0)
    session_id: UUID | None = None
    query: str
    spoken_brief: str
    research_memo: str
    citations: list[CitationSchema] = Field(default_factory=list)
    contradictions: list[ContradictionSchema] = Field(default_factory=list)
    answerability: Literal["answered", "partial", "unanswerable"]
    critic_loops_used: int = Field(default=0, ge=0, le=2)
    spoken_brief_clean: bool
    latency_ms: ResearchLatencyBreakdown = Field(default_factory=ResearchLatencyBreakdown)
    sub_queries: list[str] | None = None
    retrieved_chunks: list[dict[str, Any]] | None = None
    trace_id: str | None = None


class SessionTurnItem(StrictModel):
    """One recorded conversational turn in ``GET /api/v1/sessions/{id}/turns``."""

    turn_id: int = Field(ge=0)
    input_modality: Literal["voice", "text"]
    user_transcript: str | None = None
    spoken_brief: str | None = None
    research_memo: str | None = None
    citations: list[CitationSchema] = Field(default_factory=list)
    interrupted: bool = False
    ttfa_ms: int | None = Field(default=None, ge=0)
    total_ms: int | None = Field(default=None, ge=0)
    trace_id: str | None = None
    created_at: datetime


class SessionTurnsResponse(StrictModel):
    """Response for ``GET /api/v1/sessions/{session_id}/turns``."""

    session_id: UUID
    items: list[SessionTurnItem]
    pagination: PaginationMeta


# ==============================================================================
# WebSocket (/ws/voice) — Client → Server JSON Control Frames
# ==============================================================================


class WSAudioFormatConfig(StrictModel):
    """Negotiated PCM audio wire format for a voice session."""

    input_sample_rate: int = CANONICAL_SAMPLE_RATE_HZ
    output_sample_rate: Literal[16000, 24000] = CANONICAL_SAMPLE_RATE_HZ
    encoding: Literal["s16le"] = "s16le"
    channels: Literal[1] = CANONICAL_CHANNELS
    frame_duration_ms: Literal[20, 32] = CANONICAL_FRAME_DURATION_MS


class WSSessionOptions(StrictModel):
    """Per-session behavioral options sent in ``session_start``."""

    voice: str = "af_heart"
    doc_ids: list[UUID] | None = None
    enable_external_search: bool = True
    emit_thinking_ack: bool = True


class WSClientSessionStart(StrictModel):
    """Initial mandatory control frame sent after WS upgrade."""

    type: Literal["session_start"] = "session_start"
    protocol_version: Literal["1.0"] = "1.0"
    session_id: UUID | None = None
    audio_format: WSAudioFormatConfig = Field(default_factory=WSAudioFormatConfig)
    options: WSSessionOptions = Field(default_factory=WSSessionOptions)
    ts: int = Field(ge=0)


class WSClientPing(StrictModel):
    """Client application heartbeat."""

    type: Literal["ping"] = "ping"
    seq: int = Field(ge=0)
    ts: int = Field(ge=0)


class WSClientTextFallback(StrictModel):
    """Keyboard/text query submitted inside an active voice session."""

    type: Literal["user_text_fallback"] = "user_text_fallback"
    text: str = Field(min_length=1, max_length=4000)
    ts: int = Field(ge=0)


class WSClientBargeIn(StrictModel):
    """Explicit client-side interrupt signal."""

    type: Literal["barge_in"] = "barge_in"
    reason: str = "user_interrupt"
    cancelled_turn_id: int | None = Field(default=None, ge=0)
    ts: int = Field(ge=0)


WSClientFrame = Annotated[
    WSClientSessionStart | WSClientPing | WSClientTextFallback | WSClientBargeIn,
    Field(discriminator="type"),
]


# ==============================================================================
# WebSocket (/ws/voice) — Server → Client JSON Control Frames
# ==============================================================================


class WSServerAudioFormat(StrictModel):
    """Confirmed downlink PCM audio format and fencing header size."""

    sample_rate: int = CANONICAL_SAMPLE_RATE_HZ
    encoding: Literal["s16le"] = "s16le"
    channels: Literal[1] = CANONICAL_CHANNELS
    frame_duration_ms: Literal[20, 32] = CANONICAL_FRAME_DURATION_MS
    downlink_header_bytes: Literal[12] = BINARY_TTS_HEADER_BYTES


class WSSessionLimits(StrictModel):
    """Server-enforced session limits returned in ``session_ack``."""

    max_frame_rate_hz: int = 60
    idle_timeout_seconds: int = 300
    max_turn_duration_seconds: int = 60


class WSServerSessionAck(StrictModel):
    """Server handshake acknowledgment."""

    type: Literal["session_ack"] = "session_ack"
    protocol_version: Literal["1.0"] = "1.0"
    session_id: UUID
    server_audio_format: WSServerAudioFormat = Field(default_factory=WSServerAudioFormat)
    limits: WSSessionLimits = Field(default_factory=WSSessionLimits)
    active_providers: dict[str, str] = Field(default_factory=dict)
    ts: int = Field(ge=0)


class WSServerPong(StrictModel):
    """Heartbeat reply echoing client ``seq``."""

    type: Literal["pong"] = "pong"
    seq: int = Field(ge=0)
    ts: int = Field(ge=0)


class WSServerVADEvent(StrictModel):
    """Silero VAD state transition event."""

    type: Literal["vad_event"] = "vad_event"
    state: Literal["speech_start", "speech_end", "barge_in_detected"]
    turn_id: int = Field(ge=0)
    probability: float = Field(ge=0.0, le=1.0)
    ts: int = Field(ge=0)


class WSServerTranscript(StrictModel):
    """Partial or final STT transcript for the user utterance."""

    type: Literal["transcript"] = "transcript"
    turn_id: int = Field(ge=0)
    is_final: bool
    text: str
    language: str = "en"
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    stt_ms: int = Field(default=0, ge=0)
    ts: int = Field(ge=0)


class WSServerAckStarted(StrictModel):
    """Think-out-loud acknowledgment (< 1.0 s target) before deep research."""

    type: Literal["ack_started"] = "ack_started"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    text: str
    ts: int = Field(ge=0)


class WSServerMemoDelta(StrictModel):
    """Incremental Markdown token delta for live memo rendering."""

    type: Literal["memo_delta"] = "memo_delta"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    seq: int = Field(ge=0)
    delta: str
    ts: int = Field(ge=0)


class WSServerMemoUpdate(StrictModel):
    """Full structured snapshot replacing the rendered research memo."""

    type: Literal["memo_update"] = "memo_update"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    revision: int = Field(default=1, ge=1)
    status: Literal["draft", "final"] = "final"
    markdown: str
    citations: list[CitationSchema] = Field(default_factory=list)
    ts: int = Field(ge=0)


class WSServerBriefSentence(StrictModel):
    """Sanitized zero-Markdown spoken brief sentence paired with TTS audio."""

    type: Literal["brief_sentence"] = "brief_sentence"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    sentence_index: int = Field(ge=0)
    text: str
    ts: int = Field(ge=0)


class WSServerTTSStart(StrictModel):
    """Marks the beginning of a fenced TTS binary audio segment."""

    type: Literal["tts_start"] = "tts_start"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    segment: Literal["ack", "brief"]
    sentence_index: int = Field(default=0, ge=0)
    sample_rate: int = CANONICAL_SAMPLE_RATE_HZ
    ts: int = Field(ge=0)


class WSServerTTSEnd(StrictModel):
    """Marks normal completion of a fenced TTS binary audio segment."""

    type: Literal["tts_end"] = "tts_end"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    segment: Literal["ack", "brief"]
    total_bytes: int = Field(ge=0)
    duration_ms: int = Field(ge=0)
    ts: int = Field(ge=0)


class WSServerTTSCancel(StrictModel):
    """Hard barge-in cancellation directive fencing stale binary TTS frames."""

    type: Literal["tts_cancel"] = "tts_cancel"
    cancelled_turn_id: int = Field(ge=0)
    cancelled_generation_id: int = Field(ge=0)
    min_valid_generation_id: int = Field(ge=0)
    reason: str = "barge_in"
    ts: int = Field(ge=0)


class WSTurnMetrics(StrictModel):
    """Latency telemetry attached to ``turn_complete``."""

    vad_to_stt_ms: int = Field(default=0, ge=0)
    ttfa_ms: int = Field(default=0, ge=0)
    agent_total_ms: int = Field(default=0, ge=0)
    total_turn_ms: int = Field(default=0, ge=0)


class WSServerTurnComplete(StrictModel):
    """Finalizes a turn and reports latency telemetry."""

    type: Literal["turn_complete"] = "turn_complete"
    turn_id: int = Field(ge=0)
    generation_id: int = Field(ge=0)
    interrupted: bool = False
    answerability: Literal["answered", "partial", "unanswerable"] = "answered"
    metrics: WSTurnMetrics = Field(default_factory=WSTurnMetrics)
    trace_id: str | None = None
    ts: int = Field(ge=0)


class WSServerError(StrictModel):
    """Recoverable or fatal WebSocket protocol/provider error."""

    type: Literal["error"] = "error"
    code: str
    message: str
    fatal: bool = False
    retryable: bool = False
    turn_id: int | None = Field(default=None, ge=0)
    trace_id: str | None = None
    ts: int = Field(ge=0)


WSServerFrame = Annotated[
    WSServerSessionAck
    | WSServerPong
    | WSServerVADEvent
    | WSServerTranscript
    | WSServerAckStarted
    | WSServerMemoDelta
    | WSServerMemoUpdate
    | WSServerBriefSentence
    | WSServerTTSStart
    | WSServerTTSEnd
    | WSServerTTSCancel
    | WSServerTurnComplete
    | WSServerError,
    Field(discriminator="type"),
]
