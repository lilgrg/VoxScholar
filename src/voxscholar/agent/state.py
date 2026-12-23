"""Typed state and output DTOs for VoxScholar's multi-agent research engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal
from uuid import UUID

from voxscholar.providers.base import SearchHit
from voxscholar.storage.models import ParentContext


@dataclass(slots=True)
class CitationRecord:
    """Verified provenance link tying a claim to a local chunk or external hit."""

    citation_id: str
    source_type: Literal["local", "arxiv", "semantic_scholar", "web"]
    filename: str
    page_number: int
    doc_id: UUID | None = None
    section_title: str | None = None
    chunk_id: UUID | None = None
    url: str | None = None
    snippet: str | None = None


@dataclass(slots=True)
class ContradictionRecord:
    """Cross-source conflict surfaced by the Critic node."""

    topic: str
    claim_a: str
    claim_b: str
    severity: Literal["low", "medium", "high"] = "medium"


@dataclass(slots=True)
class LatencyBreakdown:
    """Per-node wall-clock timings in milliseconds."""

    planner: int = 0
    retrieval: int = 0
    critic: int = 0
    synthesizer: int = 0
    total: int = 0


@dataclass(slots=True)
class ResearchResult:
    """Final dual-format output returned by ``ResearchEngine.run()``."""

    query: str
    route: Literal["conversational", "single_hop", "deep_research"]
    ack_text: str | None
    spoken_brief: str
    research_memo: str
    citations: list[CitationRecord] = field(default_factory=list)
    contradictions: list[ContradictionRecord] = field(default_factory=list)
    answerability: Literal["answered", "partial", "unanswerable"] = "answered"
    critic_loops_used: int = 0
    spoken_brief_clean: bool = True
    latency_ms: LatencyBreakdown = field(default_factory=LatencyBreakdown)
    sub_queries: list[str] = field(default_factory=list)
    retrieved_contexts: list[ParentContext] = field(default_factory=list)
    external_hits: list[SearchHit] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)
