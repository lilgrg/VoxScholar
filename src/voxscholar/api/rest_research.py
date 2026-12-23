"""Text research query and session turn history REST endpoints."""

from __future__ import annotations

from uuid import UUID, uuid4

from fastapi import APIRouter, Query, Request

from voxscholar.agent.engine import ResearchEngine
from voxscholar.agent.state import CitationRecord
from voxscholar.api.schemas import (
    CitationSchema,
    ContradictionSchema,
    PaginationMeta,
    ResearchLatencyBreakdown,
    ResearchQueryRequest,
    ResearchQueryResponse,
    SessionTurnItem,
    SessionTurnsResponse,
)
from voxscholar.observability.logging import get_trace_id
from voxscholar.observability.tracing import start_span
from voxscholar.storage.models import TurnRecord
from voxscholar.storage.repository import DocumentStore

router = APIRouter(prefix="/api/v1", tags=["research"])


def _to_citation_schema(rec: CitationRecord) -> CitationSchema:
    return CitationSchema(
        citation_id=rec.citation_id,
        source_type=rec.source_type,
        doc_id=rec.doc_id,
        filename=rec.filename,
        page_number=rec.page_number,
        section_title=rec.section_title,
        chunk_id=rec.chunk_id,
        url=rec.url,
        snippet=rec.snippet,
    )


@router.post("/research/query", response_model=ResearchQueryResponse)
async def research_query(
    request: Request,
    body: ResearchQueryRequest,
) -> ResearchQueryResponse:
    """Execute a grounded multi-agent research query and return dual outputs."""
    engine: ResearchEngine = request.app.state.engine
    store: DocumentStore = request.app.state.store
    session_id = body.session_id or uuid4()
    trace_id = get_trace_id()

    existing_turns, total_existing = await store.list_turns(session_id, limit=1, offset=0)
    _ = existing_turns
    turn_id = total_existing + 1

    with start_span("turn", trace_id=trace_id, attributes={"modality": "text", "turn_id": turn_id}):
        result = await engine.run(
            body.query,
            doc_ids=body.doc_ids,
            collection=body.collection,
            enable_external_search=body.enable_external_search,
            max_critic_loops=body.max_critic_loops,
        )

    citations = [_to_citation_schema(c) for c in result.citations]
    contradictions = [
        ContradictionSchema(
            topic=c.topic,
            claim_a=c.claim_a,
            claim_b=c.claim_b,
            severity=c.severity,
        )
        for c in result.contradictions
    ]

    await store.save_turn(
        TurnRecord(
            session_id=session_id,
            turn_id=turn_id,
            input_modality="text",
            user_transcript=body.query,
            spoken_brief=result.spoken_brief,
            research_memo=result.research_memo,
            citations=[c.model_dump(mode="json") for c in citations],
            interrupted=False,
            ttfa_ms=result.latency_ms.total,
            total_ms=result.latency_ms.total,
            trace_id=trace_id,
        )
    )

    debug_chunks = None
    if body.include_debug_trace:
        debug_chunks = [
            {
                "parent_chunk_id": str(ctx.parent_chunk_id),
                "filename": ctx.filename,
                "section_title": ctx.section_title,
                "page_number": ctx.page_number,
                "score": round(ctx.score, 6),
            }
            for ctx in result.retrieved_contexts
        ]

    return ResearchQueryResponse(
        turn_id=turn_id,
        session_id=session_id,
        query=body.query,
        spoken_brief=result.spoken_brief,
        research_memo=result.research_memo,
        citations=citations,
        contradictions=contradictions,
        answerability=result.answerability,
        critic_loops_used=result.critic_loops_used,
        spoken_brief_clean=result.spoken_brief_clean,
        latency_ms=ResearchLatencyBreakdown(
            planner=result.latency_ms.planner,
            retrieval=result.latency_ms.retrieval,
            critic=result.latency_ms.critic,
            synthesizer=result.latency_ms.synthesizer,
            total=result.latency_ms.total,
        ),
        sub_queries=result.sub_queries if body.include_debug_trace else None,
        retrieved_chunks=debug_chunks,
        trace_id=trace_id,
    )


@router.get("/sessions/{session_id}/turns", response_model=SessionTurnsResponse)
async def get_session_turns(
    request: Request,
    session_id: UUID,
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
) -> SessionTurnsResponse:
    """Return ordered turn history for a voice or text research session."""
    store: DocumentStore = request.app.state.store
    turns, total = await store.list_turns(session_id, limit=limit, offset=offset)
    items = [
        SessionTurnItem(
            turn_id=t.turn_id,
            input_modality=t.input_modality,
            user_transcript=t.user_transcript,
            spoken_brief=t.spoken_brief,
            research_memo=t.research_memo,
            citations=[CitationSchema(**c) for c in t.citations],
            interrupted=t.interrupted,
            ttfa_ms=t.ttfa_ms,
            total_ms=t.total_ms,
            trace_id=t.trace_id,
            created_at=t.created_at,
        )
        for t in turns
    ]
    return SessionTurnsResponse(
        session_id=session_id,
        items=items,
        pagination=PaginationMeta(
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(items)) < total,
        ),
    )
