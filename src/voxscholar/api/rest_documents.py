"""Document ingestion, listing, inspection, and idempotent deletion routes."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from uuid import UUID, uuid4

from fastapi import APIRouter, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from voxscholar.api.schemas import (
    DocumentDeleteResponse,
    DocumentDetailResponse,
    DocumentIngestAsyncResponse,
    DocumentIngestSyncResponse,
    DocumentListResponse,
    DocumentSectionOutline,
    DocumentStats,
    DocumentSummary,
    IngestionJobStatusResponse,
    JobErrorInfo,
    PaginationMeta,
)
from voxscholar.ingestion.pipeline import (
    DocumentIngestor,
    IngestionValidationError,
    validate_upload,
)
from voxscholar.observability.logging import get_trace_id
from voxscholar.storage.models import IngestionJobRecord
from voxscholar.storage.repository import DocumentStore

router = APIRouter(prefix="/api/v1/documents", tags=["documents"])


def _job_to_response(job: IngestionJobRecord) -> IngestionJobStatusResponse:
    error_info = None
    if job.error_code or job.error_message:
        error_info = JobErrorInfo(
            code=job.error_code or "INGESTION_ERROR",
            message=job.error_message or "Document ingestion failed.",
        )
    return IngestionJobStatusResponse(
        job_id=job.job_id,
        doc_id=job.doc_id,
        filename=job.filename,
        status=job.status,
        progress_pct=job.progress_pct,
        stage_detail=job.stage_detail,
        stats=DocumentStats(
            page_count=job.page_count,
            parent_chunks=job.parent_chunks,
            child_chunks=job.child_chunks,
            tables_extracted=job.tables_extracted,
            processing_ms=job.processing_ms,
        ),
        error=error_info,
        created_at=job.created_at,
        updated_at=job.updated_at,
        completed_at=job.completed_at,
    )


@router.post("/ingest", response_model=DocumentIngestSyncResponse | DocumentIngestAsyncResponse)
async def ingest_document(
    request: Request,
    file: UploadFile = File(...),
    collection: str = Form("default"),
    async_mode: bool = Query(False, alias="async"),
) -> JSONResponse | DocumentIngestSyncResponse:
    """Ingest a document synchronously (``200``) or enqueue asynchronously (``202``)."""
    ingestor: DocumentIngestor = request.app.state.ingestor
    store: DocumentStore = request.app.state.store
    settings = request.app.state.settings

    raw_bytes = await file.read()
    filename = file.filename or "untitled.txt"

    try:
        validate_upload(filename, raw_bytes, max_size_bytes=settings.max_upload_size_bytes)
    except IngestionValidationError as exc:
        raise HTTPException(status_code=exc.status_code, detail=exc.message) from exc

    trace_id = get_trace_id()
    if async_mode:
        job_id = uuid4()
        placeholder_doc_id = uuid4()
        now = datetime.now(UTC)
        queued_job = IngestionJobRecord(
            job_id=job_id,
            doc_id=placeholder_doc_id,
            filename=filename,
            status="queued",
            progress_pct=0,
            stage_detail="queued",
            created_at=now,
            updated_at=now,
        )
        await store.save_job(queued_job)

        async def _bg_run() -> None:
            try:
                await ingestor.ingest_bytes(
                    filename,
                    raw_bytes,
                    collection=collection,
                    mime_type=file.content_type,
                    job_id=job_id,
                )
            except Exception:
                # Failure state is recorded on the job inside DocumentIngestor.
                pass

        task = asyncio.create_task(_bg_run())
        request.app.state.background_tasks.add(task)
        task.add_done_callback(request.app.state.background_tasks.discard)

        payload = DocumentIngestAsyncResponse(
            job_id=job_id,
            doc_id=placeholder_doc_id,
            filename=filename,
            status="queued",
            status_url=f"/api/v1/documents/ingest/{job_id}",
            estimated_seconds=3,
            trace_id=trace_id,
        )
        return JSONResponse(status_code=202, content=payload.model_dump(mode="json"))

    result = await ingestor.ingest_bytes(
        filename,
        raw_bytes,
        collection=collection,
        mime_type=file.content_type,
    )
    return DocumentIngestSyncResponse(
        job_id=result.job.job_id,
        doc_id=result.document.doc_id,
        filename=result.document.filename,
        mime_type=result.document.mime_type,
        sha256=result.document.sha256,
        status="completed",
        collection=result.document.collection,
        stats=DocumentStats(
            page_count=result.job.page_count,
            parent_chunks=result.job.parent_chunks,
            child_chunks=result.job.child_chunks,
            tables_extracted=result.job.tables_extracted,
            processing_ms=result.job.processing_ms,
        ),
        trace_id=trace_id,
    )


@router.get("/ingest/{job_id}", response_model=IngestionJobStatusResponse)
async def get_ingestion_job(request: Request, job_id: UUID) -> IngestionJobStatusResponse:
    """Poll the status of a queued or completed ingestion job."""
    store: DocumentStore = request.app.state.store
    job = await store.get_job(job_id)
    if job is None:
        raise HTTPException(status_code=404, detail=f"Ingestion job {job_id} not found.")
    return _job_to_response(job)


@router.get("", response_model=DocumentListResponse)
async def list_documents(
    request: Request,
    limit: int = Query(20, ge=1, le=100),
    offset: int = Query(0, ge=0),
    collection: str | None = Query(None),
) -> DocumentListResponse:
    """Return paginated document summaries."""
    store: DocumentStore = request.app.state.store
    docs, total = await store.list_documents(limit=limit, offset=offset, collection=collection)
    items: list[DocumentSummary] = []
    for doc in docs:
        p_count, c_count = await store.count_chunks(doc.doc_id)
        items.append(
            DocumentSummary(
                doc_id=doc.doc_id,
                filename=doc.filename,
                mime_type=doc.mime_type,
                size_bytes=doc.size_bytes,
                page_count=max(1, doc.page_count),
                parent_chunk_count=p_count,
                child_chunk_count=c_count,
                collection=doc.collection,
                status=doc.status,
                created_at=doc.created_at,
                updated_at=doc.updated_at,
            )
        )
    return DocumentListResponse(
        items=items,
        pagination=PaginationMeta(
            total=total,
            limit=limit,
            offset=offset,
            has_more=(offset + len(items)) < total,
        ),
    )


@router.get("/{doc_id}", response_model=DocumentDetailResponse)
async def get_document_detail(request: Request, doc_id: UUID) -> DocumentDetailResponse:
    """Fetch document metadata and parent section outline."""
    store: DocumentStore = request.app.state.store
    doc = await store.get_document(doc_id)
    if doc is None:
        raise HTTPException(status_code=404, detail=f"Document {doc_id} not found.")
    parents = await store.get_document_parents(doc_id)
    sections = [
        DocumentSectionOutline(
            parent_chunk_id=p.parent_chunk_id,
            section_title=p.section_title,
            page_start=max(1, p.page_start),
            page_end=max(1, p.page_end),
            child_chunk_count=0,
        )
        for p in parents
    ]
    return DocumentDetailResponse(
        doc_id=doc.doc_id,
        filename=doc.filename,
        mime_type=doc.mime_type,
        sha256=doc.sha256,
        size_bytes=doc.size_bytes,
        page_count=max(1, doc.page_count),
        collection=doc.collection,
        status=doc.status,
        metadata=dict(doc.metadata),
        sections=sections,
        created_at=doc.created_at,
        updated_at=doc.updated_at,
    )


@router.delete("/{doc_id}", response_model=DocumentDeleteResponse)
async def delete_document(request: Request, doc_id: UUID) -> DocumentDeleteResponse:
    """Idempotently delete a document; returns ``200 OK`` with ``deleted: false`` if absent."""
    store: DocumentStore = request.app.state.store
    deleted, p_count, c_count = await store.delete_document(doc_id)
    return DocumentDeleteResponse(
        doc_id=doc_id,
        deleted=deleted,
        deleted_parent_chunks=p_count,
        deleted_child_chunks=c_count,
        trace_id=get_trace_id(),
    )
